#!/usr/bin/env python3
"""Standalone offline ProRL rescorer + balanced `<think>` gate + neutral anti-bloat guardrail.

Builds GRPO `rows.jsonl` + `summary.json` from live on-policy Pass@8 rollouts:
  - Hard `<think>` gate: unbalanced `<think>` OR `max_turn_think_chars > 10000` -> `reward = 0.0`
  - Reward mode: `binary` (default: 1.0 valid pass, 0.0 fail) or `shaped` (recalibrated gentle shaping, floor >= 0.85,
    strictly guaranteeing positive group advantage for every valid pass)
  - Drops all `0/8` and `8/8` groups strictly by binary pass count (`1 <= n_orig_pass <= n - 1`)
  - Neutral anti-bloat guardrail (`pos/neg turn avg <think> ratio <= 1.15`, `pos avg <think> <= 950`, `fail/pass chars <= 1.45`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
from projects.appworld_ul.scaffold.protocol import (  # noqa: E402
    _FENCED_CODE_RE,
    count_code_blocks,
    extract_think_blocks,
    has_unbalanced_think_tags,
    strip_think_blocks,
)
from projects.appworld_ul.scripts.build_offline_grpo_rows import build_rows  # noqa: E402

ERR_401_422_RE = re.compile(
    r"HTTP 4(?:01|22)|4(?:01|22) \[|ERR_INVALID_PARAM|ERR_EXTRA_PARAM|"
    r"ERR_SCHEMA_VALIDATION|ERR_MISSING_REQUIRED|ERR_UNAUTHORIZED|ERR_INVALID_CREDENTIALS"
)
PYTHON_BUG_MARKERS = (
    "SyntaxError:",
    "NameError:",
    "TypeError:",
    "KeyError:",
    "AttributeError:",
    "ValueError:",
    "IndexError:",
    "ZeroDivisionError:",
    "UnboundLocalError:",
    "ModuleNotFoundError:",
    "ImportError:",
    "RuntimeError:",
    "FileNotFoundError:",
    "JSONDecodeError:",
)
HARDCODED_TOKEN_RE = re.compile(r"['\"](?:Bearer\s+)?(?:eyJ[A-Za-z0-9_.-]{9,}|tok_[A-Za-z0-9_-]{8,})['\"]")
HARDCODED_JWT_RE = re.compile(r"['\"](?:Bearer\s+)?eyJ[A-Za-z0-9_.-]{9,}['\"]")
PAGE_LIMIT_RE = re.compile(r"(?:\b|['\"])(?:page_limit|pageLimit)['\"]?\s*[:=]\s*(\d+)\b")

MAX_FAIL_ASST_CHARS = 45000
MAX_PASS_ASST_CHARS = 28000
MAX_TURN_THINK_CHARS = 10000
MAX_POS_NEG_AVG_THINK_RATIO = 1.15
MAX_POS_ADV_TURN_AVG_THINK_CHARS = 950.0
MAX_FAIL_PASS_CHAR_RATIO = 1.45
SHAPED_REWARD_FLOOR = 0.85

DEFAULT_TASKS_PATH = Path(os.environ.get("HALO_PRORL_TASKS", "/tmp/prorl_v3_4/tasks/round_3.jsonl"))
DEFAULT_ROLLOUTS_PATH = Path(os.environ.get("HALO_PRORL_ROLLOUTS", "/tmp/prorl_v3_4/r3_kept_tasks.rollouts.jsonl"))
DEFAULT_OUT_DIR = Path(os.environ.get("HALO_PRORL_OUT_DIR", "/tmp/prorl_v3_4/round_3"))


def pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def assistant_char_len(row: dict[str, Any]) -> int:
    return sum(len(m.get("content") or "") for m in (row.get("messages") or []) if m.get("role") == "assistant")


def count_401_422(row: dict[str, Any]) -> int:
    return sum(
        1
        for i, m in enumerate(row.get("messages") or [])
        if m.get("role") in ("user", "tool") and i >= 2 and ERR_401_422_RE.search(m.get("content") or "")
    )


def count_py_err(row: dict[str, Any]) -> int:
    cnt = 0
    for i, m in enumerate(row.get("messages") or []):
        if m.get("role") in ("user", "tool") and i >= 2:
            c = m.get("content") or ""
            if any(mk in c for mk in PYTHON_BUG_MARKERS) or (
                ("Traceback (most recent call last):" in c or "ExecutionError:" in c) and not ERR_401_422_RE.search(c)
            ):
                cnt += 1
    return cnt


def has_tok_pl(row: dict[str, Any]) -> tuple[bool, bool, bool, bool]:
    tok = jwt = pl = False
    for m in row.get("messages") or []:
        if m.get("role") != "assistant":
            continue
        c = m.get("content") or ""
        if HARDCODED_TOKEN_RE.search(c):
            tok = True
        if HARDCODED_JWT_RE.search(c):
            jwt = True
        code = "\n".join(cm.group(1) for cm in _FENCED_CODE_RE.finditer(strip_think_blocks(c)))
        if any(int(pm.group(1)) > 20 for pm in PAGE_LIMIT_RE.finditer(code)):
            pl = True
    return (tok or pl), tok, jwt, pl


def extract_think_stats(row: dict[str, Any]) -> dict[str, Any]:
    amsgs = [m for m in (row.get("messages") or []) if m.get("role") == "assistant"]
    unbal = sum(1 for m in amsgs if has_unbalanced_think_tags(m.get("content") or ""))
    lens = [sum(len(b) for b in extract_think_blocks(m.get("content") or "")) for m in amsgs]
    return {
        "turns": len(amsgs),
        "unbal_think_turns": unbal,
        "max_turn_think_chars": max(lens) if lens else 0,
        "avg_think_chars": statistics.mean(lens) if lens else 0.0,
        "n_think_gt4500": sum(1 for x in lens if x > 4500),
        "n_think_gt2500": sum(1 for x in lens if x > 2500),
        "n_think_1500_2500": sum(1 for x in lens if 1500 < x <= 2500),
        "turn_think_lens": lens,
    }


def compute_reward(row: dict[str, Any], *, reward_mode: str = "binary") -> tuple[float, dict[str, Any]]:
    if reward_mode not in ("binary", "shaped"):
        raise ValueError(f"Unsupported reward_mode={reward_mode!r}; expected 'binary' or 'shaped'.")
    grade = row.get("grade") or {}
    orig_pass = (
        bool(row.get("full_pass"))
        and bool(grade.get("i_tgc"))
        and bool(grade.get("tgc", True))
        and not bool(row.get("error"))
    )
    ts = extract_think_stats(row)
    n_401 = count_401_422(row)
    n_py = count_py_err(row)
    tpl, _, jwt, _ = has_tok_pl(row)
    # Hard <think> gate: unbalanced <think> or runaway single-turn think > MAX_TURN_THINK_CHARS -> reward 0.0
    if not (orig_pass and ts["unbal_think_turns"] == 0 and ts["max_turn_think_chars"] <= MAX_TURN_THINK_CHARS):
        return 0.0, {
            "passed": False,
            "orig_pass": orig_pass,
            "demoted_unbal": orig_pass and ts["unbal_think_turns"] > 0,
            "demoted_max_think": orig_pass and ts["max_turn_think_chars"] > MAX_TURN_THINK_CHARS,
            "num_401_422_errors": n_401,
            "num_python_error_turns": n_py,
            "has_jwt": jwt,
            "ts": ts,
        }
    if reward_mode == "binary":
        return 1.0, {
            "passed": True,
            "orig_pass": True,
            "demoted_unbal": False,
            "demoted_max_think": False,
            "num_401_422_errors": n_401,
            "num_python_error_turns": n_py,
            "has_jwt": jwt,
            "ts": ts,
        }
    ep = grade.get("episode_score") or {}
    irr = int(ep.get("num_irrelevant_asks", 0) or 0)
    ex = max(0, ts["turns"] - 20)
    hyg = any(
        has_unbalanced_think_tags(m.get("content") or "")
        or count_code_blocks(m.get("content") or "") == 0
        or "[THINK]" in (m.get("content") or "")
        or "[/THINK]" in (m.get("content") or "")
        for m in (row.get("messages") or [])
        if m.get("role") == "assistant"
    )
    raw = (
        1.0
        - 0.10 * irr
        - 0.015 * ex
        - (0.10 if hyg else 0.0)
        - 0.05 * n_401
        - 0.03 * max(0, n_py - 1)
        - (0.05 if tpl else 0.0)
        - 0.05 * ts["n_think_gt4500"]
    )
    return round(max(SHAPED_REWARD_FLOOR, min(1.00, raw)), 6), {
        "passed": True,
        "orig_pass": True,
        "demoted_unbal": False,
        "demoted_max_think": False,
        "num_401_422_errors": n_401,
        "num_python_error_turns": n_py,
        "has_jwt": jwt,
        "ts": ts,
    }


def enforce_positive_pass_advantages(group: list[dict[str, Any]]) -> None:
    """Ensure every valid passing rollout in a partial group has strictly positive advantage (reward > group_mean)."""
    pass_rows = [x for x in group if float(x["reward"]) > 0.0]
    k = len(pass_rows)
    if k == 0 or k == len(group):
        return
    gm = statistics.mean(float(x["reward"]) for x in group)
    if all(float(x["reward"]) > gm + 1e-9 for x in pass_rows):
        return
    # For k passes in a group of size n, m > ((k-1)*1.0 + m)/n holds whenever m > (k-1)/(n-1); rescale into [safe_floor, 1.0].
    n = len(group)
    safe_floor = min(0.99, max(SHAPED_REWARD_FLOOR, (k - 1) / max(1, n - 1) + 0.02))
    lo = min(float(x["reward"]) for x in pass_rows)
    hi = max(float(x["reward"]) for x in pass_rows)
    span = hi - lo
    for x in pass_rows:
        old_r = float(x["reward"])
        new_r = round(safe_floor + (1.0 - safe_floor) * ((old_r - lo) / span), 6) if span > 1e-12 else 1.0
        x["reward"] = new_r
        if isinstance(x.get("grade"), dict):
            x["grade"]["reward"] = new_r


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline ProRL rescorer with balanced <think> gate and anti-bloat guard.")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS_PATH)
    parser.add_argument("--rollouts", type=Path, default=DEFAULT_ROLLOUTS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--round", type=int, default=3)
    parser.add_argument("--min-groups", type=int, default=30)
    parser.add_argument("--reward-mode", choices=("binary", "shaped"), default="binary")
    parser.add_argument("--policy-checkpoint", default="/mnt/halo/checkpoints/prorl_v3_4/round_2_merged")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_tasks = read_jsonl(args.tasks)
    all_rolls = read_jsonl(args.rollouts)
    assert all_tasks and all_rolls, f"Empty inputs: tasks={len(all_tasks)}, rollouts={len(all_rolls)}"

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ts_cache: dict[tuple[str, int], dict[str, Any]] = {}
    raw_orig_passes: Counter[str] = Counter()
    raw_valid_passes: Counter[str] = Counter()
    demoted_unbal = demoted_max_think = raw_py_pass = raw_401_pass = 0

    for r in all_rolls:
        rc = dict(r)
        new_r, diag = compute_reward(rc, reward_mode=args.reward_mode)
        rc["reward"] = new_r
        if isinstance(rc.get("grade"), dict):
            rc["grade"] = dict(rc["grade"])
            rc["grade"]["reward"] = new_r
        tid = str(rc["task_id"])
        ts_cache[(tid, int(rc["attempt"]))] = diag["ts"]
        if diag["orig_pass"]:
            raw_orig_passes[tid] += 1
        if diag["passed"]:
            raw_valid_passes[tid] += 1
            raw_py_pass += diag["num_python_error_turns"]
            raw_401_pass += diag["num_401_422_errors"]
        if diag["demoted_unbal"]:
            demoted_unbal += 1
        if diag["demoted_max_think"]:
            demoted_max_think += 1
        by_task[tid].append(rc)
    for tid in by_task:
        by_task[tid].sort(key=lambda x: x["attempt"])
        if args.reward_mode == "shaped":
            enforce_positive_pass_advantages(by_task[tid])

    # Raw Pass@1/4/8 stats
    p1s, p4s, p8s = [], [], []
    per_cat = defaultdict(lambda: {"n_tasks": 0, "p1": [], "p4": [], "p8": [], "zero8": 0, "partial": 0, "all8": 0})
    z8 = pt = a8 = 0
    for t in all_tasks:
        tid, cat = str(t["task_id"]), str(t["category"])
        n, c = len(by_task[tid]), raw_orig_passes[tid]
        p1, p4, p8 = pass_at_k(n, c, 1), pass_at_k(n, c, 4), pass_at_k(n, c, 8)
        p1s.append(p1)
        p4s.append(p4)
        p8s.append(p8)
        per_cat[cat]["n_tasks"] += 1
        per_cat[cat]["p1"].append(p1)
        per_cat[cat]["p4"].append(p4)
        per_cat[cat]["p8"].append(p8)
        if c == 0:
            z8 += 1
            per_cat[cat]["zero8"] += 1
        elif c == n:
            a8 += 1
            per_cat[cat]["all8"] += 1
        else:
            pt += 1
            per_cat[cat]["partial"] += 1

    raw_pass_summary = {
        "n_tasks": len(all_tasks),
        "total_rollouts": len(all_rolls),
        "orig_pass_rollouts": sum(raw_orig_passes.values()),
        "valid_pass_rollouts": sum(raw_valid_passes.values()),
        "demoted_unbal_think": demoted_unbal,
        "demoted_max_think_gt10000": demoted_max_think,
        "pass_at_1": round(statistics.mean(p1s), 4),
        "pass_at_4": round(statistics.mean(p4s), 4),
        "pass_at_8": round(statistics.mean(p8s), 4),
        "tasks_0_of_8": z8,
        "tasks_1_to_7_of_8": pt,
        "tasks_8_of_8": a8,
        "raw_py_err_pass_turns": raw_py_pass,
        "raw_401_422_pass_turns": raw_401_pass,
        "per_category": {
            cat: {
                "n_tasks": d["n_tasks"],
                "pass_at_1": round(statistics.mean(d["p1"]), 4),
                "pass_at_4": round(statistics.mean(d["p4"]), 4),
                "pass_at_8": round(statistics.mean(d["p8"]), 4),
                "zero8": d["zero8"],
                "partial": d["partial"],
                "all8": d["all8"],
            }
            for cat, d in sorted(per_cat.items())
        },
    }

    # Filter valid candidate groups: strictly partial binary pass counts (1 <= n_orig_pass <= n - 1)
    valid_cands = []
    dropped_log = []
    for t in all_tasks:
        tid, cat = str(t["task_id"]), str(t["category"])
        grp = by_task[tid]
        n_grp = len(grp)
        n_orig = raw_orig_passes[tid]
        n_valid = raw_valid_passes[tid]
        if n_grp < 2:
            dropped_log.append({"task_id": tid, "category": cat, "reason": f"n_rollouts={n_grp}"})
            continue
        if any(x.get("error") for x in grp):
            dropped_log.append({"task_id": tid, "category": cat, "reason": "error"})
            continue
        if n_orig == 0 or n_orig == n_grp:
            dropped_log.append({"task_id": tid, "category": cat, "reason": f"non_partial_orig_pass_{n_orig}_of_{n_grp}"})
            continue
        if n_valid == 0 or n_valid == n_grp:
            dropped_log.append({"task_id": tid, "category": cat, "reason": f"non_partial_valid_pass_{n_valid}_of_{n_grp}"})
            continue
        rews = [float(x["reward"]) for x in grp]
        gm = statistics.mean(rews)
        if statistics.pstdev(rews) <= 1e-6:
            dropped_log.append({"task_id": tid, "category": cat, "reason": "degenerate_std<=1e-6"})
            continue
        if not all(r > gm + 1e-9 for r in rews if r > 0.0):
            dropped_log.append({"task_id": tid, "category": cat, "reason": "non_positive_pass_advantage"})
            continue
        p_ch = [assistant_char_len(x) for x in grp if float(x["reward"]) > 0.0]
        f_ch = [assistant_char_len(x) for x in grp if float(x["reward"]) == 0.0]
        if (max(f_ch) if f_ch else 0) > MAX_FAIL_ASST_CHARS or (max(p_ch) if p_ch else 0) > MAX_PASS_ASST_CHARS:
            dropped_log.append({"task_id": tid, "category": cat, "reason": "char_outlier"})
            continue
        if any(float(x["reward"]) > gm + 1e-9 and has_tok_pl(x)[2] for x in grp):
            dropped_log.append({"task_id": tid, "category": cat, "reason": "pos_adv_hardcoded_jwt"})
            continue
        if any(
            "[THINK]" in (m.get("content") or "") or "[/THINK]" in (m.get("content") or "")
            for x in grp
            for m in (x.get("messages") or [])
            if m.get("role") == "assistant"
        ):
            dropped_log.append({"task_id": tid, "category": cat, "reason": "bracket_think_leak"})
            continue
        valid_cands.append(t)

    def compute_metrics(tasks_subset: list[dict[str, Any]]) -> dict[str, Any]:
        pass_chars, fail_chars, pos_t, neg_t, pos_e, neg_e = [], [], [], [], [], []
        pos_unbal = neg_unbal = pos_jwt = bracket = errors = degen = non_bin = 0
        for t in tasks_subset:
            grp = by_task[str(t["task_id"])]
            rews = [float(x["reward"]) for x in grp]
            if statistics.pstdev(rews) <= 1e-6:
                degen += 1
            gm = statistics.mean(rews)
            for x in grp:
                if x.get("error"):
                    errors += 1
                rew = float(x["reward"])
                ac = assistant_char_len(x)
                ts = ts_cache[(str(x["task_id"]), int(x["attempt"]))]
                _, _, has_jwt, _ = has_tok_pl(x)
                if rew > 0.0:
                    pass_chars.append(ac)
                    if rew < 1.0:
                        non_bin += 1
                else:
                    fail_chars.append(ac)
                if rew > gm + 1e-9:
                    pos_unbal += ts["unbal_think_turns"]
                    pos_t.extend(ts["turn_think_lens"])
                    pos_e.append(ts["avg_think_chars"])
                    if has_jwt:
                        pos_jwt += 1
                elif rew < gm - 1e-9:
                    neg_unbal += ts["unbal_think_turns"]
                    neg_t.extend(ts["turn_think_lens"])
                    neg_e.append(ts["avg_think_chars"])
                for m in x.get("messages") or []:
                    if m.get("role") == "assistant" and (
                        "[THINK]" in (m.get("content") or "") or "[/THINK]" in (m.get("content") or "")
                    ):
                        bracket += 1
        pm, fm = statistics.mean(pass_chars), (statistics.mean(fail_chars) if fail_chars else 0.0)
        ptm, ntm = statistics.mean(pos_t), statistics.mean(neg_t)
        pem, nem = statistics.mean(pos_e), statistics.mean(neg_e)
        return {
            "groups": len(tasks_subset),
            "rollouts": sum(len(by_task[str(t["task_id"])]) for t in tasks_subset),
            "degenerate_groups": degen,
            "errors": errors,
            "non_binary_pass_count": non_bin,
            "pass_chars_mean": round(pm, 2),
            "fail_chars_mean": round(fm, 2),
            "fail_pass_char_ratio": round(fm / pm, 6) if fail_chars else 0.0,
            "max_pass_chars": max(pass_chars),
            "max_fail_chars": max(fail_chars) if fail_chars else 0,
            "pos_adv_unbal_think_turns": pos_unbal,
            "neg_adv_unbal_think_turns": neg_unbal,
            "pos_adv_turn_avg_think_chars": round(ptm, 2),
            "neg_adv_turn_avg_think_chars": round(ntm, 2),
            "pos_neg_turn_avg_think_ratio": round(ptm / ntm, 6),
            "pos_adv_ep_avg_think_chars": round(pem, 2),
            "neg_adv_ep_avg_think_chars": round(nem, 2),
            "pos_neg_ep_avg_think_ratio": round(pem / nem, 6),
            "bracket_leaks": bracket,
            "pos_adv_hardcoded_jwt_rollouts": pos_jwt,
        }

    # Neutral anti-bloat guardrail: keep all valid partial groups without shortest-think sorting;
    # trim only extreme outliers if the pool breaches anti-bloat ceilings.
    pooled_tasks = list(valid_cands)
    trimmed_groups: list[dict[str, Any]] = []
    metrics = compute_metrics(pooled_tasks) if pooled_tasks else {}
    while len(pooled_tasks) > args.min_groups and (
        metrics["pos_neg_turn_avg_think_ratio"] > MAX_POS_NEG_AVG_THINK_RATIO
        or metrics["pos_adv_turn_avg_think_chars"] > MAX_POS_ADV_TURN_AVG_THINK_CHARS
        or metrics["fail_pass_char_ratio"] > MAX_FAIL_PASS_CHAR_RATIO
    ):
        if metrics["fail_pass_char_ratio"] > MAX_FAIL_PASS_CHAR_RATIO:
            worst = max(pooled_tasks, key=lambda t: compute_metrics([t])["fail_pass_char_ratio"])
            reason = "guardrail_outlier_fail_pass_ratio"
        elif metrics["pos_adv_turn_avg_think_chars"] > MAX_POS_ADV_TURN_AVG_THINK_CHARS:
            worst = max(pooled_tasks, key=lambda t: compute_metrics([t])["pos_adv_turn_avg_think_chars"])
            reason = "guardrail_outlier_pos_think_chars"
        else:
            worst = max(pooled_tasks, key=lambda t: compute_metrics([t])["pos_neg_turn_avg_think_ratio"])
            reason = "guardrail_outlier_think_ratio"
        pooled_tasks.remove(worst)
        trimmed_groups.append({"task_id": worst["task_id"], "category": worst["category"], "reason": reason})
        metrics = compute_metrics(pooled_tasks)

    rng = random.Random(42 + args.round)
    rng.shuffle(pooled_tasks)
    metrics = compute_metrics(pooled_tasks)

    # Hard Guardrail Assertions
    assert len(pooled_tasks) >= args.min_groups, f"Expected >={args.min_groups} groups, got {len(pooled_tasks)}"
    assert metrics["degenerate_groups"] == 0
    assert metrics["errors"] == 0
    assert metrics["pos_adv_unbal_think_turns"] == 0
    assert metrics["pos_neg_turn_avg_think_ratio"] <= MAX_POS_NEG_AVG_THINK_RATIO
    assert metrics["pos_adv_turn_avg_think_chars"] <= MAX_POS_ADV_TURN_AVG_THINK_CHARS
    assert metrics["fail_pass_char_ratio"] <= MAX_FAIL_PASS_CHAR_RATIO
    assert metrics["bracket_leaks"] == 0
    assert metrics["pos_adv_hardcoded_jwt_rollouts"] == 0
    for t in pooled_tasks:
        rews = [float(x["reward"]) for x in by_task[str(t["task_id"])]]
        gm = statistics.mean(rews)
        assert all(r > gm + 1e-9 for r in rews if r > 0.0), f"Non-positive pass advantage in {t['task_id']}: {rews}"

    pooled_rollouts = [r for t in pooled_tasks for r in by_task[str(t["task_id"])]]
    tids = [str(t["task_id"]) for t in pooled_tasks]
    rows, build_dropped = build_rows(pooled_rollouts, tids, binarize_at=None)
    assert len(rows) == len(pooled_tasks) and build_dropped["errored_attempts"] == 0
    assert all(max(r["rewards"]) > min(r["rewards"]) for r in rows)

    all8_cnt = sum(1 for t in pooled_tasks if all(float(x["reward"]) > 0.0 for x in by_task[str(t["task_id"])]))
    assert all8_cnt == 0
    write_jsonl(args.out_dir / "selected_tasks.jsonl", pooled_tasks)
    write_jsonl(args.out_dir / "selected_rollouts.jsonl", pooled_rollouts)
    write_jsonl(args.out_dir / "rows.jsonl", rows)

    summary = {
        "round": args.round,
        "reward_mode": args.reward_mode,
        "policy_checkpoint": args.policy_checkpoint,
        "raw_pass_summary": raw_pass_summary,
        "dynamic_sampling": {
            "partial_kept_final": len(pooled_tasks) - all8_cnt,
            "all8_added": all8_cnt,
            "trimmed_for_guardrail": len(trimmed_groups),
            "final_groups": len(pooled_tasks),
            "final_rows": len(rows),
            "final_rollouts": len(pooled_rollouts),
            "category_counts": dict(sorted(Counter(str(t["category"]) for t in pooled_tasks).items())),
            "dropped_count": len(dropped_log),
            "dropped_reasons": dict(sorted(Counter(d["reason"] for d in dropped_log).items())),
            "trimmed_groups": trimmed_groups,
        },
        "final_metrics": metrics,
        "guardrails_passed": True,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
