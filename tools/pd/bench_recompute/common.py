"""Input and result contracts for the standalone single-GPU P1 benchmark."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Case:
    case_id: str
    source_token_ids: tuple[int, ...]
    input_token_ids: tuple[int, ...]
    matches: tuple[tuple[int, int, int], ...]
    purpose: str = "synthetic"
    teacher_token_ids: tuple[int, ...] = ()
    expected_token_ids: tuple[int, ...] = ()


def _tokens(value, name: str, *, allow_empty: bool = False) -> tuple[int, ...]:
    if not isinstance(value, list) or (not value and not allow_empty):
        raise ValueError(f"{name} must be a {'possibly empty ' if allow_empty else ''}token list")
    if any(type(t) is not int or t < 0 for t in value):
        raise ValueError(f"{name} must contain nonnegative integer token IDs")
    return tuple(value)


def load_cases(path: Path) -> list[Case]:
    cases, names = [], set()
    allowed = {"id", "source_token_ids", "input_token_ids", "matches", "purpose",
               "teacher_token_ids", "expected_token_ids"}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        if not isinstance(raw, dict) or set(raw) - allowed:
            raise ValueError(f"line {number}: invalid/unknown case fields")
        name = raw.get("id")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError(f"line {number}: case id must be nonempty and unique")
        names.add(name)
        source = _tokens(raw.get("source_token_ids"), "source_token_ids")
        target = _tokens(raw.get("input_token_ids"), "input_token_ids")
        matches, occupied = [], set()
        if not isinstance(raw.get("matches"), list):
            raise ValueError(f"{name}: matches must be a list")
        for item in raw["matches"]:
            if (not isinstance(item, dict)
                or set(item) != {"source_start", "target_start", "length"}):
                raise ValueError(f"{name}: invalid fragment mapping")
            start, dst, length = (item[k] for k in ("source_start", "target_start", "length"))
            if any(type(v) is not int for v in (start, dst, length)):
                raise ValueError(f"{name}: mapping values must be integers")
            if start < 0 or dst < 0 or length <= 0 or start % 256 or dst % 16 or length % 256:
                raise ValueError(f"{name}: source blocks must align to 256, target to 16")
            if start + length > len(source) or dst + length > len(target):
                raise ValueError(f"{name}: mapping outside sequence")
            positions = set(range(dst, dst + length))
            if occupied & positions:
                raise ValueError(f"{name}: overlapping target matches")
            if source[start:start + length] != target[dst:dst + length]:
                raise ValueError(f"{name}: source and target token IDs do not match")
            occupied.update(positions)
            matches.append((start, dst, length))
        purpose = raw.get("purpose", "synthetic")
        if purpose not in ("synthetic", "quality"):
            raise ValueError(f"{name}: purpose must be synthetic or quality")
        teacher = _tokens(raw.get("teacher_token_ids", []),
                          "teacher_token_ids", allow_empty=True)
        expected = _tokens(raw.get("expected_token_ids", []),
                           "expected_token_ids", allow_empty=True)
        if purpose == "quality" and not expected:
            raise ValueError(f"{name}: labeled quality cases require expected_token_ids")
        cases.append(Case(name, source, target, tuple(matches), purpose, teacher, expected))
    if not cases:
        raise ValueError("workload is empty")
    return cases


def summary(samples: list[float]) -> dict:
    if not samples or any(not math.isfinite(v) or v < 0 for v in samples):
        raise ValueError("timing samples must be finite and nonnegative")
    ordered = sorted(samples)
    return {"median_ms": statistics.median(ordered),
            "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
            "min_ms": ordered[0], "samples": len(ordered)}


def paired_summary(pairs: list[dict], seed: int = 20261129) -> dict:
    a = [p["exact_ms"] for p in pairs]
    b = [p["selective_ms"] for p in pairs]
    full, selective = summary(a), summary(b)
    delta = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    bootstrap = sorted(statistics.median(rng.choices(delta, k=len(delta))) for _ in range(1000))
    rounds = sorted({p["round"] for p in pairs})
    return {"exact": full, "selective": selective,
            "median_reduction_pct": 100 * (1 - selective["median_ms"] / full["median_ms"])
            if full["median_ms"] else None,
            "paired_median_saved_ms": statistics.median(delta),
            "paired_bootstrap_ci95_saved_ms": [bootstrap[24], bootstrap[974]],
            "round_median_saved_ms": {
                str(r): statistics.median(p["exact_ms"] - p["selective_ms"]
                                         for p in pairs if p["round"] == r) for r in rounds},
            "ci_scope": "within-run paired samples; not independent-server confidence"}


def load_policy(path: Path | None) -> dict | None:
    if path is None:
        return None
    policy = json.loads(path.read_text())
    required = {"max_mean_kl", "min_teacher_top1_agreement", "max_task_accuracy_drop",
                "min_exact_task_accuracy",
                "min_quality_cases", "required_benefit_case_ids", "min_ttft_reduction_pct"}
    if not isinstance(policy, dict) or set(policy) != required:
        raise ValueError(f"quality policy requires exactly {sorted(required)}")
    for key in ("max_mean_kl", "min_teacher_top1_agreement", "max_task_accuracy_drop",
                "min_exact_task_accuracy",
                "min_ttft_reduction_pct"):
        v = policy[key]
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError(f"invalid policy {key}")
    if any(policy[k] > 1 for k in ("min_teacher_top1_agreement", "max_task_accuracy_drop",
                                  "min_exact_task_accuracy")):
        raise ValueError("agreement and accuracy-drop thresholds must be fractions in [0,1]")
    if type(policy["min_quality_cases"]) is not int or policy["min_quality_cases"] < 1:
        raise ValueError("min_quality_cases must be a positive integer")
    ids = policy["required_benefit_case_ids"]
    if not isinstance(ids, list) or not ids or any(not isinstance(v, str) or not v for v in ids):
        raise ValueError("required_benefit_case_ids must be a nonempty list of case IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("required_benefit_case_ids must be unique")
    return policy


def assess_gate(results: list[dict], policy: dict | None, device_name: str) -> dict:
    # This status never authorizes P2/P3 or rewrites E0. Human confirmation remains mandatory.
    if policy is None:
        return {"status": "UNASSESSED", "reason": "no predeclared quality/benefit policy",
                "promotion_authorized": False}
    reasons = []
    def number(v):
        return type(v) in (int, float) and math.isfinite(v)

    ratios = {v["ratio"] for r in results for v in r["variants"]}
    if not results or not ratios:
        reasons.append("incomplete results or empty ratio set")
    if any(not number(r) or not 0 < r <= 1 for r in ratios):
        reasons.append("invalid ratio")
    for r in results:
        seen = [v["ratio"] for v in r["variants"]]
        if set(seen) != ratios or len(seen) != len(ratios):
            reasons.append(f"{r['id']}: incomplete or duplicate variants")
    if device_name != "NVIDIA GeForce RTX 4090":
        reasons.append("target device is not standard RTX 4090")
    labels = [r for r in results if r["purpose"] == "quality"]
    if len(labels) < policy["min_quality_cases"]:
        reasons.append("insufficient labeled quality cases")
    for r in results:
        if not r["exact_validation"]["passed"] or not r["material_unchanged"]:
            reasons.append(f"{r['id']}: exact validation/material invariant failed")
    for ratio in sorted(ratios):
        variants = [v for r in labels for v in r["variants"] if v["ratio"] == ratio]
        if variants:
            if any(not number(v["teacher_forcing"]["mean_kl"])
                   or not number(v["teacher_forcing"]["top1_agreement"])
                   or v["teacher_forcing"]["mean_kl"] < 0
                   or v["teacher_forcing"]["mean_kl"] > policy["max_mean_kl"]
                   or not policy["min_teacher_top1_agreement"]
                   <= v["teacher_forcing"]["top1_agreement"] <= 1
                   for v in variants):
                reasons.append(f"ratio {ratio}: teacher-forcing threshold failed")
            if any(type(v["task_exact_correct"]) is not bool
                   or type(v["task_selective_correct"]) is not bool for v in variants):
                reasons.append(f"ratio {ratio}: missing task labels or results")
            else:
                exact_accuracy = statistics.mean(v["task_exact_correct"] for v in variants)
                drop = statistics.mean(v["task_exact_correct"] - v["task_selective_correct"]
                                       for v in variants)
                if exact_accuracy < policy["min_exact_task_accuracy"]:
                    reasons.append(f"ratio {ratio}: exact baseline task accuracy too low")
                if drop > policy["max_task_accuracy_drop"]:
                    reasons.append(f"ratio {ratio}: task accuracy drop exceeded")
        required = policy["required_benefit_case_ids"]
        for name in required:
            found = [v for r in results if r["id"] == name
                     for v in r["variants"] if v["ratio"] == ratio]
            if len(found) != 1:
                reasons.append(f"{name}/{ratio}: missing performance result")
                continue
            t = found[0]["performance"]
            numbers = [t["median_reduction_pct"], *t["paired_bootstrap_ci95_saved_ms"],
                       *t["round_median_saved_ms"].values()]
            if (not all(number(x) for x in numbers)
                or t["median_reduction_pct"] <= policy["min_ttft_reduction_pct"]
                or t["paired_bootstrap_ci95_saved_ms"][0] <= 0
                or len(t["round_median_saved_ms"]) < 3
                or any(x <= 0 for x in t["round_median_saved_ms"].values())):
                reasons.append(f"{name}/{ratio}: repeated positive TTFT benefit not demonstrated")
    return {"status": "FAIL" if reasons else "CANDIDATE_PASS", "reasons": reasons,
            "promotion_authorized": False}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    return value
