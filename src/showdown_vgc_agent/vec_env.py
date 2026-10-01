"""Parallel environment construction for training.

A single VGCDoublesEnv runs at ~63 steps/s, which is not a compute limit
- almost all of that time is spent waiting on websocket round trips to
the Showdown server. Running several envs in separate processes lifts
that to ~136 at 8 envs and ~199 at 18 envs across 3 servers, which is
the difference between a 6.4-hour experiment and a 2-hour one.

Everything here has to survive `spawn` (the only start method on
Windows): the env factory is a module-level function applied with
`functools.partial`, so the child re-imports this module rather than
inheriting the parent's memory.

The ceiling turns out not to be on this side at all: Showdown is a
single-threaded Node process, and it saturates one core at roughly 147
steps/s no matter how many workers are pointed at it (measured 63 fps at
1 env, 136 at 8, 146 at 16, 147 at 24, with node pegged at ~84% of a
core). So envs are sharded across *several* servers on consecutive
ports - see `--server-ports` in train.py and the README for launching
them.

Two collision hazards that only appear with multiple processes:

- `AccountConfiguration.generate` increments a *module-global* counter,
  which restarts at zero in every spawned child. `VGCDoublesEnv`'s own
  two agents are safe (poke-env generates those with `rand=True`, a
  random suffix), but poke-env's `Player.__init__` is not, so every
  worker's scripted opponent would try to log in as "MegaSimpleHeuri 1".
  The opponent is built with an explicit random-suffix account below.
- That opponent also has no reason to hold a websocket at all: inside
  `SingleAgentWrapper` it is only a *policy*, and the opponent side of
  the battle is physically played by the env's internal `agent2`. So it
  is constructed with `start_listening=False`, which both removes the
  login entirely and saves N idle connections.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from poke_env import LocalhostServerConfiguration, ServerConfiguration
from poke_env.environment.single_agent_wrapper import SingleAgentWrapper
from poke_env.ps_client import AccountConfiguration
from poke_env.teambuilder import ConstantTeambuilder
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor

from showdown_vgc_agent.config import BATTLE_FORMAT, load_team
from showdown_vgc_agent.envs import VGCDoublesEnv
from showdown_vgc_agent.masking import FlattenActionMaskWrapper, mask_fn
from showdown_vgc_agent.joint_actions import JointActionWrapper
from showdown_vgc_agent.patches import apply_poke_env_patches
from showdown_vgc_agent.players import OPPONENTS, LeaguePlayer
from showdown_vgc_agent.team_pool import RandomPoolTeambuilder


class OpponentControlWrapper(gym.Wrapper):
    """Outermost wrapper, and the trainer's only handle on a worker.

    With the env living in another process, `SelfPlayCallback` can no
    longer keep a reference to the opponent player and mutate it - the
    only channel is `VecEnv.env_method`, which resolves the method name
    on whatever object the worker holds, i.e. the outermost wrapper.
    Hence `load_opponent_policy` here.

    `action_masks` has to be re-exported for the same reason: gymnasium
    1.3 dropped `Wrapper.__getattr__`, so nothing is forwarded through a
    wrapper chain implicitly any more, and sb3-contrib looks the method
    up via `env_method("action_masks")`. The ActionMasker is held
    directly rather than walked to, so inserting wrappers can't break it.
    """

    def __init__(self, env: gym.Env, masker: ActionMasker, opponent: Any, battle_env=None) -> None:
        super().__init__(env)
        self._masker = masker
        self._opponent = opponent
        self._battle_env = battle_env

    def action_masks(self):
        return self._masker.action_masks()

    def step(self, action):
        result = self.env.step(action)
        battle_env = self._battle_env
        state = tuple((b.battle_tag, b.turn, b.wait, b.teampreview,
            b.last_request.get("rqid"),
            tuple(m.selected_in_teampreview for m in b.team.values()))
            for b in (battle_env.battle1, battle_env.battle2))
        self._stalled_steps = getattr(self, "_stalled_steps", 0) + 1 if state == getattr(self, "_last_state", None) else 0
        self._last_state = state
        if self._stalled_steps >= 8:
            raise RuntimeError(f"Battle did not advance for 8 transitions: {state}; "
                f"to_move={(battle_env.agent1_to_move, battle_env.agent2_to_move)}; "
                f"requests={(battle_env.battle1.last_request, battle_env.battle2.last_request)}")
        return result

    def load_opponent_policy(self, model_path: str) -> None:
        """Point the self-play opponent at a saved snapshot.

        Snapshots travel as file paths rather than as pickled weights:
        the policy carries an optimizer and schedule closures that don't
        pickle cleanly, and a path costs one 16 MB read per rollout
        instead of pushing the same bytes down every worker's pipe.
        """
        from sb3_contrib import MaskablePPO

        policy = MaskablePPO.load(model_path, device="cpu").policy
        policy.set_training_mode(False)
        self._opponent.set_policy(policy)


def build_team(name: str, seed: int | None = None) -> str | RandomPoolTeambuilder:
    """A fixed team file, or "pool" to draw a fresh one every battle.

    Varying both rosters trains preview and battle decisions across team
    compositions. Fixed teams remain useful for targeted matchup tests.

    `seed` is for benchmarking: unseeded, two models being compared draw
    different teams for themselves, adding a variance term to exactly the
    comparison the benchmark exists to make. Training gives each worker
    a different seed so they do not all draw the same sequence.
    """
    if name not in {"pool", "pool:train", "pool:eval", "pool:all"}:
        return load_team(name)
    return RandomPoolTeambuilder(seed=seed, split=name.split(":")[-1] if ":" in name else "train")


def localhost_server(port: int) -> ServerConfiguration:
    """poke-env's LocalhostServerConfiguration, on an arbitrary port."""
    if port == 8000:
        return LocalhostServerConfiguration
    return ServerConfiguration(
        f"ws://localhost:{port}/showdown/websocket",
        LocalhostServerConfiguration.authentication_url,
    )


def make_env(
    team_name: str,
    opponent_name: str,
    opponent_team: str,
    server_port: int = 8000,
    torch_threads: int = 1,
    seed: int | None = None,
    obs_version: int = 5,
    league_anchor: str = "heuristic",
    anchor_share: float = 0.2,
) -> gym.Env:
    """Build one fully wrapped training env. Runs inside the worker."""
    import torch

    # Each worker is I/O bound on the websocket; letting all of them spin
    # up a full intra-op thread pool just makes them fight for the cores
    # the learner and the Showdown servers need.
    torch.set_num_threads(torch_threads)
    # Long runs die on rare poke-env message-parse failures; see patches.py.
    apply_poke_env_patches()

    battle_env = VGCDoublesEnv(
        battle_format=BATTLE_FORMAT,
        team=build_team(team_name, seed=seed),
        server_configuration=localhost_server(server_port),
        # VGCDoublesEnv handles preview selection separately from switch
        # validation, so all six roster slots remain selectable.
        choose_on_teampreview=True,
        # poke-env reports server choice rejections at level 25, below the
        # default WARNING threshold. Keep the actual cause in training logs.
        log_level=25,
        # Never silently replace policy actions with random turns.
        strict=True,
        obs_version=obs_version,
    )
    # The opponent side of the battle is actually played by the env's
    # internal agent2 (which inherited our team above - a mirror match);
    # the SingleAgentWrapper `opponent` below is only the *policy* driving
    # it and never builds a team. So the opponent's team is swapped on
    # agent2 directly: "pool" draws a fresh random team from teams/pool/
    # (validated by ingest_teams) every battle so the agent doesn't
    # overfit to one matchup; any other value is a team file under teams/.
    # The pool RNG is left unseeded so the workers don't all march through
    # the same team sequence in lockstep.
    opponent_builder = build_team(opponent_team, seed=None if seed is None else seed + 1)
    battle_env.agent2._team = ConstantTeambuilder(opponent_builder) if isinstance(opponent_builder, str) else opponent_builder

    if opponent_name == "self":
        # Armed by SelfPlayCallback via load_opponent_policy(). Sampled
        # (non-deterministic) actions so the learner faces a varied
        # opponent rather than one farmable deterministic line.
        opponent = LeaguePlayer(
            seed=seed,
            anchor=league_anchor,
            anchor_share=anchor_share,
            deterministic=False,
            battle_format=BATTLE_FORMAT,
            start_listening=False,
        )
    else:
        opponent = OPPONENTS[opponent_name](
            battle_format=BATTLE_FORMAT,
            account_configuration=AccountConfiguration.generate(
                opponent_name, rand=True
            ),
            start_listening=False,
        )

    masker = ActionMasker(
        JointActionWrapper(FlattenActionMaskWrapper(SingleAgentWrapper(battle_env, opponent))), mask_fn
    )
    # Monitor supplies rollout/ep_rew_mean and ep_len_mean. SB3 adds it
    # automatically when handed a raw env, but not when handed a VecEnv,
    # so it has to be explicit here or those curves silently disappear.
    return OpponentControlWrapper(Monitor(masker), masker, opponent, battle_env)
