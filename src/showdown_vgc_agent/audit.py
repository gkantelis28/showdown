"""Record policy battles for a decision audit.

Plays a saved model against a scripted opponent exactly as play.py does,
and additionally writes, per battle:

  battles.jsonl    both teams, preview choices, winner, turn count
  decisions.jsonl  every decision of both sides: actives, field, the
                   legal joint-action count, the chosen orders in a
                   structured form (move, target, type effectiveness,
                   target hp, mega...), and for the policy its full
                   top-k distribution and value estimate
  observations.npz the exact policy observation and joint mask per
                   policy decision, keyed by decision id, so counterfactual
                   probes can be run offline without replaying battles
  logs/<tag>.log   the raw simulator protocol (for outcome analysis)
  replays/         HTML replays viewable in a browser

The opponent is recorded too: the scripted heuristic is a useful
reference for what a simple damage-maximizer does in the same states.

    python -m showdown_vgc_agent.audit models/mc_campaign/round_008.zip \
        --vs heuristic --battles 600 --seed 505 --out models/audit/r8_heuristic
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import uuid
from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Discrete
from poke_env.battle import DoubleBattle, Move, Pokemon
from poke_env.player.battle_order import DoubleBattleOrder
from poke_env.ps_client import AccountConfiguration
from sb3_contrib import MaskablePPO

from showdown_vgc_agent.config import BATTLE_FORMAT
from showdown_vgc_agent.envs import VGCDoublesEnv, _effectiveness, embed_for_policy
from showdown_vgc_agent.joint_actions import SLOT_ACTIONS, decode_action, joint_mask
from showdown_vgc_agent.patches import apply_poke_env_patches
from showdown_vgc_agent.play import wilson_interval
from showdown_vgc_agent.players import OPPONENTS, PolicyPlayer
from showdown_vgc_agent.vec_env import build_team, localhost_server

TOP_K = 5


def mon_state(mon: Pokemon | None) -> dict | None:
    if mon is None:
        return None
    return {
        "species": mon.species,
        "hp": round(mon.current_hp_fraction, 3),
        "status": mon.status.name if mon.status else None,
        "boosts": {k: v for k, v in (mon.boosts or {}).items() if v},
        "first_turn": mon.first_turn,
        "protect_counter": mon.protect_counter,
        "types": [t.name for t in mon.types if t is not None],
        "spe": mon.base_stats["spe"],
    }


def team_state(battle: DoubleBattle) -> list[dict]:
    return [{
        "species": m.species, "item": m.item, "ability": m.ability,
        "moves": list(m.moves)[:4], "selected": m.selected_in_teampreview,
    } for m in battle.team.values()]


def field_state(battle: DoubleBattle) -> dict:
    return {
        "weather": [w.name for w in battle.weather],
        "fields": [f.name for f in battle.fields],
        "own_side": [s.name for s in battle.side_conditions],
        "opp_side": [s.name for s in battle.opponent_side_conditions],
    }


def describe_slot(sub, battle: DoubleBattle, pos: int) -> dict:
    """Structured description of one slot's order, from that side's view."""
    order = getattr(sub, "order", None)
    if isinstance(order, Pokemon):
        return {"kind": "switch", "species": order.species, "hp": round(order.current_hp_fraction, 3)}
    if not isinstance(order, Move):
        return {"kind": "pass" if order == "/choose pass" or order is None else str(order)}
    foes = battle.opponent_active_pokemon
    target = getattr(sub, "move_target", 0)
    user = battle.active_pokemon[pos]
    entry = {
        "kind": "move", "move": order.id, "bp": order.base_power,
        "category": order.category.name, "type": order.type.name if order.type else None,
        "target": target, "target_kind": str(getattr(order, "request_target", None) or order.target),
        "mega": bool(getattr(sub, "mega", False)), "protect": bool(order.is_protect_move),
        "eff": [_effectiveness(order.type, f) if f is not None and (order.base_power or 0) > 0 else None
                for f in foes],
        "foe_hp": [round(f.current_hp_fraction, 3) if f is not None and not f.fainted else None for f in foes],
        "stab": bool(user is not None and order.type in user.types),
    }
    if target in (1, 2) and foes[target - 1] is not None:
        entry["target_species"] = foes[target - 1].species
    elif target in (-1, -2):
        ally = battle.active_pokemon[-target - 1]
        entry["target_species"] = ally.species if ally is not None else None
        entry["targets_ally"] = -target - 1 != pos
    return entry


def describe_order(order, battle: DoubleBattle) -> list[dict]:
    if not isinstance(order, DoubleBattleOrder):
        return [{"kind": str(order)}]
    return [describe_slot(sub, battle, pos)
            for pos, sub in enumerate((order.first_order, order.second_order))]


class AuditSink:
    def __init__(self, out: Path) -> None:
        self.out = out
        if any((out / name).exists() for name in ("decisions.jsonl", "battles.jsonl")):
            raise FileExistsError(f"Audit output already exists: {out}; choose a fresh directory")
        (out / "logs").mkdir(parents=True, exist_ok=True)
        self._decisions = (out / "decisions.jsonl").open("w", encoding="utf-8")
        self._battles = (out / "battles.jsonl").open("w", encoding="utf-8")
        self.observations: dict[str, np.ndarray] = {}
        self.masks: dict[str, np.ndarray] = {}
        self._count = 0

    def decision(self, record: dict, observation=None, mask=None) -> str:
        self._count += 1
        record["id"] = f"d{self._count}"
        if observation is not None:
            self.observations[record["id"]] = observation.astype(np.float32)
            self.masks[record["id"]] = np.packbits(mask)
        self._decisions.write(json.dumps(record) + "\n")
        return record["id"]

    def battle(self, record: dict) -> None:
        self._battles.write(json.dumps(record) + "\n")
        self._battles.flush()

    def close(self) -> None:
        self._decisions.close()
        self._battles.close()
        ids = sorted(self.observations, key=lambda k: int(k[1:]))
        np.savez_compressed(self.out / "observations.npz", ids=np.array(ids),
                            obs=np.stack([self.observations[i] for i in ids]) if ids else np.zeros((0,)),
                            masks=np.stack([self.masks[i] for i in ids]) if ids else np.zeros((0,)))


def policy_distribution(policy, observation, mask) -> tuple[np.ndarray, float]:
    with torch.no_grad():
        obs_tensor, _ = policy.obs_to_tensor(observation)
        dist = policy.get_distribution(obs_tensor, action_masks=mask[None, :])
        probs = dist.distribution.probs[0].cpu().numpy()
        value = float(policy.predict_values(obs_tensor)[0, 0])
    return probs, value


def slot_label(action: int, battle: DoubleBattle, pos: int) -> str:
    if action == 0:
        return "pass"
    team = list(battle.team.values())
    if action < 7:
        return f"switch {team[action - 1].species}"
    mon = battle.active_pokemon[pos]
    moves = list(mon.moves.values())[:4] if mon is not None else []
    index, target = (action - 7) % 20 // 5, (action - 7) % 5 - 2
    name = moves[index].id if index < len(moves) else f"move{index}"
    return f"{name}@{target}" + ("+mega" if action >= 27 else "")


class AuditPolicyPlayer(PolicyPlayer):
    def __init__(self, sink: AuditSink, preview_mode="learned", preview_seed=0, **kwargs) -> None:
        super().__init__(**kwargs)
        self._sink = sink
        if preview_mode not in ("learned", "random"):
            raise ValueError(f"Unknown preview mode: {preview_mode}")
        self._preview_mode = preview_mode
        self._preview_rng = random.Random(preview_seed)

    def _choose(self, battle, observation, mask, kind):
        probs, value = policy_distribution(self._policy, observation, mask)
        action = int(np.argmax(probs)) if self._deterministic else int(np.random.choice(len(probs), p=probs))
        top = np.argsort(-probs)[:TOP_K]
        record = {
            "battle": battle.battle_tag, "side": "policy", "kind": kind, "turn": battle.turn,
            "legal": int(mask.sum()), "value": round(value, 3),
            "prob": round(float(probs[action]), 4),
            "entropy": round(float(-(probs[probs > 0] * np.log(probs[probs > 0])).sum()), 4),
            "action": [int(a) for a in decode_action(action)],
            "top": [[[slot_label(int(a), battle, p) for p, a in enumerate(decode_action(i))],
                     round(float(probs[i]), 4)] for i in top if probs[i] > 0],
        }
        return action, record

    def teampreview(self, battle):
        if self._preview_mode == "random":
            team = list(battle.team.values())
            picks = self._preview_rng.sample(range(1, len(team) + 1), 4)
            for step in range(2):
                pair = picks[2 * step:2 * step + 2]
                remaining = len(team) - 2 * step
                self._sink.decision({
                    "battle": battle.battle_tag, "side": "policy", "kind": f"preview{step + 1}",
                    "turn": battle.turn, "preview_mode": "random", "action": pair,
                    "picked": [team[i - 1].species for i in pair],
                    "opponent_preview": [m.species for m in battle.teampreview_opponent_team],
                    "prob": 1 / (remaining * (remaining - 1)),
                })
            return "/team " + "".join(map(str, picks))
        if not isinstance(self._policy.action_space, Discrete):
            return self.random_teampreview(battle)
        self._activate_policy(battle)
        team = list(battle.team.values())
        previous = [m.selected_in_teampreview for m in team]
        picked = []
        try:
            for step in range(2):
                observation = embed_for_policy(self._policy, battle)
                mask = joint_mask(VGCDoublesEnv.get_action_mask(battle))
                action, record = self._choose(battle, observation, mask, f"preview{step + 1}")
                pair = [int(a) for a in decode_action(action)]
                record["picked"] = [team[i - 1].species for i in pair]
                record["opponent_preview"] = [m.species for m in battle.teampreview_opponent_team]
                self._sink.decision(record, observation, mask)
                picked.extend(pair)
                for index in pair:
                    team[index - 1]._selected_in_teampreview = True
        finally:
            for mon, selected in zip(team, previous):
                mon._selected_in_teampreview = selected
        return "/team " + "".join(map(str, picked))

    def choose_move(self, battle: DoubleBattle):
        self._activate_policy(battle)
        observation = embed_for_policy(self._policy, battle)
        mask = joint_mask(VGCDoublesEnv.get_action_mask(battle))
        kind = "force_switch" if any(battle.force_switch) else "move"
        action, record = self._choose(battle, observation, mask, kind)
        order = VGCDoublesEnv.action_to_order(decode_action(action), battle, strict=True)
        record.update(own=[mon_state(m) for m in battle.active_pokemon],
                      foe=[mon_state(m) for m in battle.opponent_active_pokemon],
                      field=field_state(battle), orders=describe_order(order, battle),
                      can_mega=list(battle.can_mega_evolve),
                      bench=[mon_state(m) for m in battle.available_switches[0]])
        self._sink.decision(record, observation, mask)
        return order


def recording_opponent(base, sink: AuditSink):
    class Recorder(base):
        def choose_move(self, battle):
            order = super().choose_move(battle)
            if isinstance(battle, DoubleBattle) and not battle.teampreview:
                sink.decision({
                    "battle": battle.battle_tag, "side": "opponent", "turn": battle.turn,
                    "kind": "force_switch" if any(battle.force_switch) else "move",
                    "own": [mon_state(m) for m in battle.active_pokemon],
                    "foe": [mon_state(m) for m in battle.opponent_active_pokemon],
                    "orders": describe_order(order, battle),
                })
            return order
    Recorder.__name__ = base.__name__
    return Recorder


def battle_record(tag, battle, opponent_battle) -> dict:
    def brought(b):
        side = (b.last_request or {}).get("side", {}).get("pokemon", [])
        return [p["details"].split(",")[0] for p in side]
    leads = {"p1": [], "p2": []}
    for message in battle._replay_data:
        if len(message) > 2 and message[1] == "switch":
            side = message[2][:2]
            if len(leads[side]) < 2 and message[2][2] in "ab":
                leads[side].append(message[3].split(",")[0])
    own_role = battle.player_role
    opp_role = "p2" if own_role == "p1" else "p1"
    return {
        "battle": tag, "won": battle.won, "turns": battle.turn, "policy_role": own_role,
        "team": team_state(battle), "opponent_team": team_state(opponent_battle) if opponent_battle else None,
        "brought": brought(battle), "opponent_brought": brought(opponent_battle) if opponent_battle else None,
        "leads": leads[own_role], "opponent_leads": leads[opp_role],
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_path")
    parser.add_argument("--vs", choices=sorted(OPPONENTS), required=True)
    parser.add_argument("--battles", type=int, default=300)
    parser.add_argument("--seed", type=int, default=505)
    parser.add_argument("--team", default="pool:eval")
    parser.add_argument("--opponent-team", default="pool:eval")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--preview", choices=("learned", "random"), default="learned",
                        help="Evaluation-only preview ablation; battle policy stays unchanged")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=None)
    args = parser.parse_args()

    if args.battles < 1 or args.concurrency < 1 or args.torch_threads < 1:
        parser.error("battles, concurrency and torch-threads must be positive")
    torch.set_num_threads(args.torch_threads)
    apply_poke_env_patches()
    # Loading checkpoints can restore seeded RNG state; use OS randomness for
    # account names so simultaneous audits cannot collide after loading a model.
    policy = MaskablePPO.load(args.model_path, device="cpu").policy
    args.out.mkdir(parents=True, exist_ok=True)
    sink = AuditSink(args.out)
    server = localhost_server(args.server_port)
    # Same team seeding as play.py so audits line up with benchmark runs.
    player = AuditPolicyPlayer(
        account_configuration=AccountConfiguration(f"AuditPolicy{uuid.uuid4().hex[:7]}", None),
        sink=sink, policy=policy, preview_mode=args.preview, preview_seed=args.seed + 20_000,
        deterministic=not args.stochastic, battle_format=BATTLE_FORMAT,
        team=build_team(args.team, seed=args.seed + 10_000), server_configuration=server,
        max_concurrent_battles=args.concurrency, save_replays=str(args.out / "replays"),
    )
    opponent = recording_opponent(OPPONENTS[args.vs], sink)(
        account_configuration=AccountConfiguration(f"Opponent{uuid.uuid4().hex[:10]}", None),
        battle_format=BATTLE_FORMAT, team=build_team(args.opponent_team, seed=args.seed),
        server_configuration=server, max_concurrent_battles=args.concurrency,
    )
    try:
        await asyncio.wait_for(player.battle_against(opponent, n_battles=args.battles),
                               timeout=args.timeout or max(300, args.battles * 30))
    finally:
        for tag, battle in player.battles.items():
            (args.out / "logs" / f"{tag}.log").write_text(
                "\n".join("|".join(m) for m in battle._replay_data), encoding="utf-8")
            if battle.finished:
                sink.battle(battle_record(tag, battle, opponent.battles.get(tag)))
        sink.close()
    won, finished = player.n_won_battles, player.n_finished_battles
    lo, hi = wilson_interval(won, finished)
    summary = {**{k: str(v) for k, v in vars(args).items()}, "format": BATTLE_FORMAT,
               "wins": won, "finished": finished, "win_rate": won / max(finished, 1), "wilson_95": [lo, hi]}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Won {won} / {finished} ({won / max(finished, 1):.1%}, 95% CI {lo:.1%}-{hi:.1%})")


if __name__ == "__main__":
    asyncio.run(main())
