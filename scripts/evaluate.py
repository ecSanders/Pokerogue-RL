"""Fixed evaluation: every agent plays the same held-out seeds from wave 1; report waves and gate clears
with confidence intervals.

Protocol (2026-11-13), meant to be the numbers that get reported:
  - seeds "eval-0", "eval-1", ... (never used in training, which uses run-name seeds); the same seeds for
    every agent, so differences between agents can be paired per seed
  - fresh starts at wave 1, no snapshots, --max-wave 1001 (reaching 1001 ends the episode as a win)
  - policies sample their actions as in training, from a generator seeded per episode, so an evaluation
    is exactly reproducible; --greedy takes the most likely action instead
  - the heuristic and random agents can be evaluated alongside as baselines

Usage:
  python scripts/evaluate.py --tag 2026-11-13 --episodes 200 --workers 6 \\
      wave-base-v1 wave-deaths-curr heuristic random --compare wave-deaths-curr:wave-deaths-ctrl
Agents are run names (runs/NAME/policy.pt), checkpoint paths, or "heuristic" / "random".
Writes results/eval/TAG/{episodes.jsonl, summary.json, summary.md}; reruns skip agents already done.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import random
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pokerogue_rl import features as F  # noqa: E402
from pokerogue_rl.agents import RandomAgent  # noqa: E402
from pokerogue_rl.agents.heuristic import HeuristicAgent  # noqa: E402
from pokerogue_rl.agents.policy_agent import PolicyAgent  # noqa: E402
from pokerogue_rl.policy import encode_step, to_tensors  # noqa: E402
from pokerogue_rl.sim_client import SimClient, launch_sims  # noqa: E402
from pokerogue_rl.strategy import StrategyTracker  # noqa: E402

GATES = (50, 100, 150, 200, 250, 300, 350, 400, 450, 500)


class SeededPolicyAgent(PolicyAgent):
    """PolicyAgent whose sampling uses its own generator, reseeded each episode (reproducible)."""

    def __init__(self, checkpoint: str, greedy: bool):
        super().__init__(checkpoint, greedy=greedy)
        self.gen = torch.Generator()

    def reseed(self, seed: str) -> None:
        self.gen.manual_seed(zlib.crc32(seed.encode()))

    def act(self, obs: dict) -> int:
        if obs["kind"] not in self.kinds:
            return self.helper.act(obs)
        self.helper._update_carry(obs["party"])
        obs = self.tm_memory.filter(obs)
        with torch.no_grad():
            logits, _ = self.policy(to_tensors(F.stack([encode_step(obs)]), torch.device("cpu")))
        if self.greedy:
            action = int(logits.argmax(-1))
        else:
            action = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=self.gen))
        self.tm_memory.note(obs, action)
        return action


def make_agent(spec: str, greedy: bool):
    """(agent factory, checkpoint info) for a run name, checkpoint path, or baseline name."""
    if spec == "heuristic":
        return HeuristicAgent, {}
    if spec == "random":
        return RandomAgent, {}
    path = Path(spec) if spec.endswith(".pt") else ROOT / "runs" / spec / "policy.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    info = {"checkpoint": str(path), "update": ckpt.get("update"), "step": ckpt.get("step")}
    return (lambda: SeededPolicyAgent(str(path), greedy)), info


def play(sim: SimClient, agent, seed: str, max_wave: int) -> dict:
    if hasattr(agent, "reseed"):
        agent.reseed(seed)
    if isinstance(agent, RandomAgent):
        agent.rng = random.Random(seed)
    agent.reset()
    strategy = StrategyTracker()
    resp = sim.reset(seed=seed, max_wave=max_wave)
    steps = 0
    while not resp["done"]:
        action = agent.act(resp["obs"])
        strategy.note(resp["obs"], action)
        resp = sim.step(action)
        steps += 1
    final = resp["obs"]
    return {"seed": seed, "wave": final["wave"], "reason": resp["info"]["reason"], "steps": steps,
            **{k: v for k, v in strategy.summary(final).items() if k in ("ball_frac", "carry_level", "lures", "pokerus")}}


def evaluate_agent(spec: str, args, group) -> list[dict]:
    factory, _ = make_agent(spec, args.greedy)
    jobs: queue.Queue = queue.Queue()
    for i in range(args.episodes):
        jobs.put(i)
    records: list[dict] = []
    lock = threading.Lock()

    def worker(sim: SimClient):
        agent = factory()
        while True:
            try:
                i = jobs.get_nowait()
            except queue.Empty:
                return
            rec = play(sim, agent, f"eval-{i}", args.max_wave)
            with lock:
                records.append({"agent": spec, "episode": i, **rec})

    threads = [threading.Thread(target=worker, args=(c,)) for c in group.clients]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return sorted(records, key=lambda r: r["episode"])


def bootstrap_ci(x: np.ndarray, stat=np.mean, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    s = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)])
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def summarize(recs: list[dict], info: dict) -> dict:
    w = np.array([r["wave"] for r in recs], float)
    lo, hi = bootstrap_ci(w)
    gates = {}
    for g in GATES:
        reached = sum(r["wave"] > g or (r["wave"] == g and r["reason"] == "game_over") for r in recs)
        cleared = sum(r["wave"] > g for r in recs)
        if reached:
            gates[g] = {"reached": reached, "reached_frac": reached / len(recs), "cleared": cleared,
                        "clear_rate": cleared / reached, "clear_ci": wilson(cleared, reached)}
    return {**info, "episodes": len(recs), "wave_mean": float(w.mean()), "wave_ci": (lo, hi),
            "wave_median": float(np.median(w)), "wave_p90": float(np.percentile(w, 90)), "wave_max": int(w.max()),
            "ball_frac": float(np.mean([r.get("ball_frac", 0) for r in recs])), "gates": gates}


def paired(a: list[dict], b: list[dict]) -> dict:
    wa = {r["seed"]: r["wave"] for r in a}
    wb = {r["seed"]: r["wave"] for r in b}
    common = sorted(set(wa) & set(wb))
    d = np.array([wa[s] - wb[s] for s in common], float)
    lo, hi = bootstrap_ci(d)
    return {"episodes": len(common), "mean_diff": float(d.mean()), "ci": (lo, hi),
            "a_better": int((d > 0).sum()), "b_better": int((d < 0).sum())}


def write_markdown(path: Path, tag: str, args, summaries: dict, comparisons: dict) -> None:
    lines = [f"# Evaluation {tag}", "",
             f"{args.episodes} episodes per agent on seeds eval-0..eval-{args.episodes - 1}, wave 1 starts, "
             f"max wave {args.max_wave}, {'greedy' if args.greedy else 'sampled (seeded per episode)'} actions. "
             "CIs are 95% (bootstrap for waves, Wilson for clear rates).", "",
             "| Agent | Steps | Mean wave [95% CI] | Median | p90 | Max | Ball throws | "
             + " | ".join(f"Wave {g} clear (reached)" for g in GATES[:6]) + " |",
             "|" + "---|" * (7 + 6)]
    for spec, s in sorted(summaries.items(), key=lambda kv: -kv[1]["wave_mean"]):
        steps = f"{s['step'] / 1e6:.0f}M" if s.get("step") else "—"
        cells = []
        for g in GATES[:6]:
            gg = s["gates"].get(g) or s["gates"].get(str(g))
            cells.append(f"{gg['clear_rate']:.0%} ({gg['reached']})" if gg else "—")
        lines.append(f"| {spec} | {steps} | {s['wave_mean']:.1f} [{s['wave_ci'][0]:.1f}, {s['wave_ci'][1]:.1f}] | "
                     f"{s['wave_median']:.0f} | {s['wave_p90']:.0f} | {s['wave_max']} | {s['ball_frac']:.0%} | "
                     + " | ".join(cells) + " |")
    if comparisons:
        lines += ["", "Paired comparisons (same seeds): mean wave difference A - B [95% CI], seeds where each is ahead.", "",
                  "| A vs B | Mean difference [95% CI] | A ahead | B ahead |", "|---|---|---|---|"]
        for k, c in comparisons.items():
            lines.append(f"| {k} | {c['mean_diff']:+.1f} [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}] | {c['a_better']} | {c['b_better']} |")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("agents", nargs="+")
    p.add_argument("--tag", required=True, help="results/eval/TAG")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-wave", type=int, default=1001)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--compare", nargs="*", default=[], help="A:B pairs for paired differences")
    args = p.parse_args()
    torch.set_num_threads(1)

    out = ROOT / "results" / "eval" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    ep_file = out / "episodes.jsonl"
    done: dict[str, list[dict]] = {}
    if ep_file.exists():
        for line in ep_file.read_text().splitlines():
            r = json.loads(line)
            done.setdefault(r["agent"], []).append(r)
    infos = {}
    group = launch_sims(args.workers, request_timeout=300)
    try:
        for spec in args.agents:
            infos[spec] = make_agent(spec, args.greedy)[1]
            if len(done.get(spec, [])) >= args.episodes:
                print(f"{spec}: already evaluated", flush=True)
                continue
            t = time.time()
            recs = evaluate_agent(spec, args, group)
            done[spec] = recs
            with ep_file.open("a") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            s = summarize(recs, infos[spec])
            print(f"{spec}: mean wave {s['wave_mean']:.1f} [{s['wave_ci'][0]:.1f}, {s['wave_ci'][1]:.1f}] "
                  f"max {s['wave_max']} ({time.time() - t:.0f}s)", flush=True)
    finally:
        group.close()

    summaries = {spec: summarize(done[spec][: args.episodes], infos[spec]) for spec in args.agents}
    comparisons = {}
    for pair in args.compare:
        a, b = pair.split(":")
        if a in done and b in done:
            comparisons[f"{a} vs {b}"] = paired(done[a][: args.episodes], done[b][: args.episodes])
    meta = {"tag": args.tag, "episodes": args.episodes, "max_wave": args.max_wave, "greedy": args.greedy,
            "seeds": f"eval-0..eval-{args.episodes - 1}"}
    (out / "summary.json").write_text(json.dumps({"protocol": meta, "agents": summaries, "paired": comparisons},
                                                 indent=2, default=list))
    write_markdown(out / "summary.md", args.tag, args, summaries, comparisons)
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
