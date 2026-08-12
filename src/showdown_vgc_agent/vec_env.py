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
from showdown_vgc_agent.patches import apply_poke_env_patches
from showdown_vgc_agent.players import OPPONENTS, PolicyPlayer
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

    def __init__(self, env: gym.Env, masker: ActionMasker, opponent: Any) -> None:
        super().__init__(env)
        self._masker = masker
        self._opponent = opponent

    def action_masks(self):
        return self._masker.action_masks()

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


def build_team(name: str) -> str | RandomPoolTeambuilder:
    """A fixed team file, or "pool" to draw a fresh one every battle.

    Training on a single team caps what team preview can ever learn: with
    our six constant, one best-four is optimal against every opponent, and
    that is exactly what the first team-preview run produced - the same
    four in 200 of 200 battles. Varying our own roster is what makes the
    pick a function of the matchup rather than a constant.
    """
    return RandomPoolTeambuilder() if name == "pool" else load_team(name)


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
        team=build_team(team_name),
        server_configuration=localhost_server(server_port),
        # Random lead selection for now: poke-env 0.15's teampreview action
        # masks are inconsistent for VGC (the mask offers all 6 mons but the
        # validator rejects the two it considers "active"), which stalls the
        # env when leads are picked via actions.
        choose_on_teampreview=False,
        # poke-env's action masks have rough edges in doubles (teampreview,
        # simultaneous force-switches); strict=False degrades a mask/state
        # mismatch to a random move + warning instead of crashing training.
        strict=False,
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
    if opponent_team == "pool":
        battle_env.agent2._team = RandomPoolTeambuilder()
    else:
        battle_env.agent2._team = ConstantTeambuilder(load_team(opponent_team))

    if opponent_name == "self":
        # Armed by SelfPlayCallback via load_opponent_policy(). Sampled
        # (non-deterministic) actions so the learner faces a varied
        # opponent rather than one farmable deterministic line.
        opponent = PolicyPlayer(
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
        FlattenActionMaskWrapper(SingleAgentWrapper(battle_env, opponent)), mask_fn
    )
    # Monitor supplies rollout/ep_rew_mean and ep_len_mean. SB3 adds it
    # automatically when handed a raw env, but not when handed a VecEnv,
    # so it has to be explicit here or those curves silently disappear.
    return OpponentControlWrapper(Monitor(masker), masker, opponent)
