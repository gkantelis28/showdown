"""Train a VGC doubles agent via self-play against a scripted opponent.

Requires a local Pokemon Showdown server running (see README.md) unless
you point --server at a remote one.
"""

from __future__ import annotations

import argparse
import copy
import random
from collections import deque
from pathlib import Path

from poke_env import LocalhostServerConfiguration
from poke_env.environment.single_agent_wrapper import SingleAgentWrapper
from poke_env.teambuilder import ConstantTeambuilder
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from showdown_vgc_agent.config import BATTLE_FORMAT, load_team
from showdown_vgc_agent.envs import VGCDoublesEnv
from showdown_vgc_agent.features import VGCFeaturesExtractor
from showdown_vgc_agent.masking import FlattenActionMaskWrapper, mask_fn
from showdown_vgc_agent.players import OPPONENTS, PolicyPlayer
from showdown_vgc_agent.team_pool import RandomPoolTeambuilder


class SelfPlayCallback(BaseCallback):
    """Drive the snapshot opponent for self-play training.

    Keeps a rolling pool of recent policy snapshots; after every rollout
    the opponent is re-armed with a random one. Playing against a pool
    (rather than only the latest self) damps the rock-paper-scissors
    cycling that pure latest-self-play is prone to.
    """

    def __init__(self, opponent: PolicyPlayer, pool_size: int = 10, verbose: int = 0):
        super().__init__(verbose)
        self._opponent = opponent
        self._snapshots: deque = deque(maxlen=pool_size)

    def _snapshot(self) -> None:
        self._snapshots.append(
            {k: v.detach().cpu().clone() for k, v in self.model.policy.state_dict().items()}
        )

    def _on_training_start(self) -> None:
        self._opponent.set_policy(copy.deepcopy(self.model.policy))
        self._opponent._policy.set_training_mode(False)
        self._snapshot()

    def _on_rollout_end(self) -> None:
        self._snapshot()
        self._opponent._policy.load_state_dict(random.choice(list(self._snapshots)))

    def _on_step(self) -> bool:
        return True


class WinRateCallback(BaseCallback):
    """Log rolling win rate to the SB3 logger (stdout + TensorBoard).

    Counts battle outcomes from episode-terminal rewards: with
    victory_value=30 in calc_reward, the terminal reward's sign is
    decided by the battle result. (The poke-env players' own win
    counters are useless here - env.reset() wipes them every episode.)
    """

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._battles = 0
        self._wins = 0
        self._rollout_battles = 0
        self._rollout_wins = 0

    def _on_step(self) -> bool:
        for done, reward in zip(self.locals["dones"], self.locals["rewards"]):
            if done:
                self._rollout_battles += 1
                self._rollout_wins += int(reward > 0)
        return True

    def _on_rollout_end(self) -> None:
        if self._rollout_battles:
            self.logger.record(
                "battle/win_rate", self._rollout_wins / self._rollout_battles
            )
        self._battles += self._rollout_battles
        self._wins += self._rollout_wins
        self.logger.record("battle/total_battles", self._battles)
        self._rollout_battles = self._rollout_wins = 0

    @property
    def totals(self) -> tuple[int, int]:
        return self._wins + self._rollout_wins, self._battles + self._rollout_battles


def build_env(
    team: str, opponent_name: str, opponent_team: str
) -> tuple[ActionMasker, object]:
    """Returns (wrapped env, opponent player). The opponent is exposed so
    self-play can re-arm its policy between rollouts."""
    battle_env = VGCDoublesEnv(
        battle_format=BATTLE_FORMAT,
        team=team,
        server_configuration=LocalhostServerConfiguration,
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
    if opponent_team == "pool":
        pool = RandomPoolTeambuilder()
        battle_env.agent2._team = pool
        print(f"Opponent samples from a pool of {len(pool)} validated teams.")
    else:
        battle_env.agent2._team = ConstantTeambuilder(load_team(opponent_team))
    if opponent_name == "self":
        # Snapshot of our own policy; sampled (non-deterministic) actions
        # so the learner faces a varied opponent. The policy is armed by
        # SelfPlayCallback at training start. start_listening=False: this
        # player only *decides* - the env's agent2 does the battling.
        opponent = PolicyPlayer(
            deterministic=False,
            battle_format=BATTLE_FORMAT,
            start_listening=False,
        )
    else:
        opponent = OPPONENTS[opponent_name](
            battle_format=BATTLE_FORMAT,
            server_configuration=LocalhostServerConfiguration,
        )
    single_agent_env = SingleAgentWrapper(battle_env, opponent)
    flattened_env = FlattenActionMaskWrapper(single_agent_env)
    return ActionMasker(flattened_env, mask_fn), opponent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--team",
        default="sample_team.txt",
        help="Team file name under teams/ (Showdown export format).",
    )
    parser.add_argument(
        "--opponent",
        choices=[*sorted(OPPONENTS), "self"],
        default="max_damage",
        help='Scripted opponent to train against, or "self" for self-play '
        "against snapshots of the agent's own policy.",
    )
    parser.add_argument(
        "--opponent-team",
        default="pool",
        help='"pool" (default) samples a random validated team from teams/pool/ '
        "each battle; otherwise a team file name under teams/.",
    )
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="PPO learning rate (default 1e-4). SB3's 3e-4 default was too "
        "hot for the wider obs-v4 network - approx_kl climbed to 0.26.",
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=4,
        help="PPO epochs per rollout (default 4; SB3's default of 10 "
        "re-fits the same batch until the policy drifts far off-trust-region).",
    )
    parser.add_argument(
        "--target-kl",
        type=float,
        default=0.03,
        help="Stop a rollout's epochs early once approx_kl exceeds this "
        "(default 0.03). SB3 defaults to None, i.e. no limit at all.",
    )
    parser.add_argument(
        "--net-arch",
        default="512,256",
        help="Comma-separated hidden layer sizes for the policy/value MLP "
        "(default 512,256 for the ~1000-dim obs-v4 feature space; SB3's "
        "default 64,64 bottlenecks it badly). Ignored when --load is given.",
    )
    parser.add_argument("--save-path", default="models/ppo_vgc")
    parser.add_argument(
        "--load",
        default=None,
        help="Path to a saved model (.zip) to continue training from.",
    )
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=20_000,
        help="Save a checkpoint every N steps (0 disables).",
    )
    args = parser.parse_args()

    team = load_team(args.team)
    env, opponent = build_env(team, args.opponent, args.opponent_team)

    if args.load:
        model = MaskablePPO.load(args.load, env=env, tensorboard_log="runs")
        print(f"Resumed from {args.load} at {model.num_timesteps} steps.")
    else:
        # Custom extractor turns the observation's trailing item/ability/
        # move vocab indices into learned embeddings and normalizes the
        # continuous head (see features.py). The net must be wide enough to
        # actually use the ~1000-dim feature space - SB3's default [64, 64]
        # bottlenecks it (obs-v3 plateaued low with the default).
        net_arch = [int(w) for w in args.net_arch.split(",")]
        model = MaskablePPO(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log="runs",
            learning_rate=args.learning_rate,
            n_epochs=args.n_epochs,
            target_kl=args.target_kl,
            policy_kwargs={
                "features_extractor_class": VGCFeaturesExtractor,
                "net_arch": net_arch,
            },
        )

    save_path = Path(args.save_path)
    win_cb = WinRateCallback()
    callbacks: list[BaseCallback] = [win_cb]
    if args.opponent == "self":
        callbacks.append(SelfPlayCallback(opponent))
    if args.checkpoint_freq:
        callbacks.append(
            CheckpointCallback(
                save_freq=args.checkpoint_freq,
                save_path=str(save_path.parent / "checkpoints"),
                name_prefix=save_path.name,
            )
        )
    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        reset_num_timesteps=not args.load,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))
    wins, battles = win_cb.totals
    print(
        f"Saved model to {save_path}.zip "
        f"({wins}/{battles} battles won, {wins / max(battles, 1):.1%})"
    )


if __name__ == "__main__":
    main()
