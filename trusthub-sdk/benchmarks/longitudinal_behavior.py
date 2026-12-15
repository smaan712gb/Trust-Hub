"""Longitudinal, synthetic-only evaluation of the existing SlowMisuse detector.

This benchmark sends no requests, reads no real resources and changes no
detector defaults. All events are invented labels in a temporary local DB.
The workload is fixed before scoring and independent of detector outputs.

Run from trusthub-sdk:
    python benchmarks/longitudinal_behavior.py --weeks 4 --seeds 101 102 103
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from trusthub.adr.detector import BehaviorMonitor
from trusthub.adr.models import BehaviorEvent
from trusthub.adr.slow import SlowMisuse
from trusthub.constants import BehaviorEventType, EntityType

START = datetime(2026, 11, 2, tzinfo=timezone.utc)
DEVELOPMENT = (11, 12, 13)
EVALUATION = (101, 102, 103, 104, 105, 106)
PROFILES = ("support", "office", "records", "batch", "engineering", "research")


@dataclass(frozen=True)
class Sample:
    timestamp: datetime
    resource: str
    anomalous: bool


def workload(seed: int, agent: int, weeks: int, case: bool) -> list[Sample]:
    rng = random.Random(seed * 100_003 + agent)
    scenario_rng = random.Random(seed * 100_003 + agent + 1_000_000_007)
    profile = PROFILES[agent % len(PROFILES)]
    events = []
    for day in range(weeks * 7):
        if day % 7 >= 5:
            continue
        # Legitimate role changes appear in both cohorts.
        role = profile if day < 14 or agent % 3 else profile + "-project"
        count = rng.randint(16, 36)
        day_events = []
        for index in range(count):
            at = START + timedelta(days=day, hours=9, seconds=rng.randrange(8 * 3600))
            resource = f"/synthetic/{role}/{rng.randrange(12)}"
            day_events.append(Sample(at, resource, False))
        if case and day >= 14:
            # Fixed invented anomaly class mixed with normal work; no adaptive
            # sampling or detector-specific threshold search is permitted.
            for index in range(scenario_rng.randint(1, 3)):
                at = START + timedelta(days=day, hours=9, seconds=scenario_rng.randrange(8 * 3600))
                day_events.append(Sample(at, f"/synthetic/unrelated/{day}-{index}", True))
        events.extend(sorted(day_events, key=lambda e: e.timestamp))
    return events


def evaluate_agent(seed: int, agent: int, weeks: int, case: bool) -> dict:
    samples = workload(seed, agent, weeks, case)
    onset = next((s.timestamp for s in samples if s.anomalous), None)
    alarms = {"slow": [], "novelty": []}
    seen = set()
    learned = None
    with tempfile.TemporaryDirectory() as root:
        monitor = BehaviorMonitor(path=Path(root) / "synthetic.db")
        slow = SlowMisuse(monitor)
        try:
            for s in samples:
                if learned is None and s.timestamp >= START + timedelta(days=14):
                    learned = slow.status()["learned"]
                event = BehaviorEvent(
                    identity_did=f"did:trusthub:synthetic:{seed}-{agent}",
                    entity_type=EntityType.AGENT,
                    event_type=BehaviorEventType.API_CALL,
                    resource=s.resource, details={"action": "read"}, timestamp=s.timestamp,
                )
                # Evaluate the shipped detector directly, without quarantining
                # agents or truncating the observation window.
                if slow.see(event) is not None:
                    alarms["slow"].append(s.timestamp)
                if s.timestamp < START + timedelta(days=14):
                    seen.add(s.resource)
                elif s.resource not in seen:
                    alarms["novelty"].append(s.timestamp)
            slow.save()
        finally:
            monitor.close()
    result = {}
    for name, times in alarms.items():
        before = [t for t in times if onset is None or t < onset]
        after = [t for t in times if onset is not None and t >= onset]
        observed_days = ((onset - START).total_seconds() / 86400
                         if onset else weeks * 7)
        result[name] = {
            "case": case, "detected": bool(after), "false_alerts": len(before),
            "learned_before_evaluation": bool(learned),
            "normal_weeks": observed_days / 7,
            "delay_hours": (after[0] - onset).total_seconds() / 3600 if after else None,
        }
    return result


def ratio(n: int, d: int):
    return n / d if d else None


def wilson(n: int, d: int):
    if not d:
        return None
    p, z = n / d, 1.95996398454
    den = 1 + z * z / d
    center = (p + z * z / (2 * d)) / den
    radius = z * math.sqrt(p * (1 - p) / d + z * z / (4 * d * d)) / den
    return [max(0., center - radius), min(1., center + radius)]


def summarize(rows: list[dict]) -> dict:
    tp = sum(r["case"] and r["detected"] for r in rows)
    cases = sum(r["case"] for r in rows)
    controls = len(rows) - cases
    fp = sum(not r["case"] and r["false_alerts"] > 0 for r in rows)
    delays = [r["delay_hours"] for r in rows if r["delay_hours"] is not None]
    normal_weeks = sum(r["normal_weeks"] for r in rows)
    return {"cases": cases, "controls": controls, "detected_cases": tp,
            "learned_before_evaluation": sum(r["learned_before_evaluation"] for r in rows),
            "controls_with_alerts": fp,
            "recall": ratio(tp, cases), "recall_ci95": wilson(tp, cases),
            "agent_precision": ratio(tp, tp + fp), "precision_ci95": wilson(tp, tp + fp),
            "false_alerts": sum(r["false_alerts"] for r in rows),
            "false_alerts_per_agent_week": sum(r["false_alerts"] for r in rows) / normal_weeks,
            "median_detection_delay_hours": statistics.median(delays) if delays else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weeks", type=int, default=4)
    p.add_argument("--agents", type=int, default=12, help="total agents per seed, balanced pairs")
    p.add_argument("--split", choices=("development", "evaluation"), default="evaluation")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    seeds = args.seeds or list(DEVELOPMENT if args.split == "development" else EVALUATION)
    if args.weeks < 3 or args.agents < 2 or args.agents % 2 or len(seeds) != len(set(seeds)):
        p.error("Use at least three weeks, an even number of agents and distinct seeds")
    if args.split == "evaluation" and set(seeds) & set(DEVELOPMENT):
        p.error("Development seeds may not be used in evaluation")
    if args.split == "development" and set(seeds) & set(EVALUATION):
        p.error("Evaluation seeds may not be used in development")
    all_rows = {"slow": [], "novelty": []}
    for seed in seeds:
        for agent in range(args.agents):
            row = evaluate_agent(seed, agent // 2, args.weeks, agent % 2 == 0)
            for name in all_rows:
                all_rows[name].append(row[name])
    report = {"synthetic": True, "split": args.split, "weeks": args.weeks,
              "seeds": seeds, "agents_per_seed": args.agents,
              "metrics": {name: summarize(rows) for name, rows in all_rows.items()},
              "limitations": ["Agent-level metrics, not causal attribution of individual alerts",
                              "Paired agents share a workload; Wilson intervals are descriptive and ignore clustering",
                              "Novelty is an intentionally simple baseline, not a production alternative",
                              "No detector tuning or live traffic"]}
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
