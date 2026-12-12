#!/usr/bin/env python3
"""STEP 2A: Live On-Policy Rollout Collection + Concise-<think> Error-Aware Reward Scoring + Dynamic Sampling
for ProRL Round k in [1, 2, 3] on HF 1x H200 (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0).

Volumes:
  -v hf://buckets/sinisterbandit01/halo-runs:/mnt/halo:rw
  -v hf://mistralai/Ministral-3-14B-Instruct-2512-BF16:/models/base:ro
Secrets:
  HF_TOKEN, NEBIUS_API_KEY
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from merge_utils import (  # noqa: E402
    BUCKET_ROOT,
    PRORL_CKPT_ROOT,
    TRAIN_REPO,
    ensure_round_k_merged,
    extract_fork_code,
    log,
    stage_checkpoint_locally,
)

WORK = Path(os.environ.get("HALO_WORK_DIR", "/tmp/work"))
FORK_DIR = WORK / "fork"
ROLLOUT_VENV = Path(os.environ.get("HALO_ROLLOUT_VENV", "/opt/rollout_venv"))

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


def pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def setup_rollout_venv(fork_dir: Path) -> Path:
    """Lightweight isolated venv for --suite compiled (installs appworld package for answer_to_text, no data download)."""
    t0 = time.time()
    log("Setting up isolated rollout venv (compiled suite, no AppWorld DB download needed)...")
    setup_text = (fork_dir / "projects" / "appworld_ul" / "setup_appworld.sh").read_text(encoding="utf-8")
    m = re.search(r'^APPWORLD_COMMIT="([0-9a-f]{40})"$', setup_text, flags=re.MULTILINE)
    assert m, "Could not extract APPWORLD_COMMIT from setup_appworld.sh"
    commit = m.group(1)

    pkgs = [
        f"appworld @ https://github.com/StonyBrookNLP/appworld/archive/{commit}.tar.gz",
        "sqlmodel==0.0.44",
        "pydantic<2.14",
        "pydantic-extra-types==2.11.1",
        "fastapi==0.136.3",
        "freezegun==1.5.1",
        "sqlalchemy==2.0.58",
        "sqlalchemy-utils==0.43.0",
        "openai",
        "pyyaml",
        "packaging",
        "huggingface_hub",
    ]
    uv_bin = shutil.which("uv")
    if uv_bin:
        subprocess.run([uv_bin, "venv", "--seed", str(ROLLOUT_VENV)], check=True)
        vpy = ROLLOUT_VENV / "bin" / "python"
        subprocess.run([uv_bin, "pip", "install", "--python", str(vpy), *pkgs], check=True)
    else:
        subprocess.run([sys.executable, "-m", "venv", str(ROLLOUT_VENV)], check=True)
        vpy = ROLLOUT_VENV / "bin" / "python"
        subprocess.run([str(ROLLOUT_VENV / "bin" / "pip"), "install", "--no-cache-dir", "-q", *pkgs], check=True)
    log(f"Rollout venv ready in {time.time() - t0:.1f}s")
    return vpy


def wait_for_vllm(base_url: str, wanted_model: str, proc: subprocess.Popen, timeout_s: int = 600) -> None:
    t0 = time.time()
    url = base_url.rstrip("/") + "/models"
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited prematurely with rc={proc.returncode}")
        try:
            req = urllib.request.Request(url, headers={"Authorization": "Bearer EMPTY"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ids = [x["id"] for x in data.get("data", [])]
            if wanted_model in ids:
                log(f"vLLM ready in {time.time() - t0:.1f}s; models={ids}")
                return
        except Exception:
            pass
        time.sleep(5)
    raise RuntimeError(f"Timed out waiting for vLLM {wanted_model}")


def run_smoke_curl(base_url: str, model: str, fork_dir: Path, smoke_path: Path) -> None:
    sys.path.insert(0, str(fork_dir))
    from projects.appworld_ul.scaffold.protocol import build_system_prompt  # noqa: PLC0415

    sys_prompt = build_system_prompt(
        {
            "gmail": "Email client for searching, reading, and deleting messages.",
            "supervisor": "Supervisor API for ask_user and complete_task.",
        },
        {"first_name": "Alex", "last_name": "Rivera", "email": "alex@example.com"},
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Find and delete all spam emails from my Gmail account."},
        ],
        "temperature": 0.0,
        "max_tokens": 512,
        "seed": 0,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8")
    smoke_path.write_text(raw, encoding="utf-8")
    obj = json.loads(raw)
    choice = obj["choices"][0]
    content = choice["message"].get("content") or ""
    has_open = "<think>" in content
    has_close = "</think>" in content
    has_bracket = "[THINK]" in content or "[/THINK]" in content
    has_python = "```python" in content
    log(
        f"SMOKE finish_reason={choice.get('finish_reason')!r} usage={obj.get('usage')} "
        f"has_<think>={has_open} has_</think>={has_close} has_[THINK]={has_bracket} has_python={has_python}"
    )
    log(f"SMOKE preview: {content[:260]!r}")
    assert has_open and has_close and has_python and not has_bracket, f"Smoke check failed: {content!r}"


def build_round_grpo_dataset(
    *,
    round_num: int,
    tasks_path: Path,
    rollouts_path: Path,
    out_dir: Path,
    fork_dir: Path,
    reward_mode: str = "binary",
) -> dict[str, Any]:
    """Rescore live rollouts, apply ProRL Dynamic Sampling & Hard Guardrails, write rows.jsonl + summary.json."""
    sys.path.insert(0, str(fork_dir))
    from projects.appworld_ul.scaffold.protocol import (  # noqa: PLC0415
        _FENCED_CODE_RE,
        count_code_blocks,
        extract_think_blocks,
        has_unbalanced_think_tags,
        strip_think_blocks,
    )
    from projects.appworld_ul.scripts.build_offline_grpo_rows import build_rows  # noqa: PLC0415

    all_tasks = read_jsonl(tasks_path)
    all_rollouts_raw = read_jsonl(rollouts_path)
    log(f"Rescoring Round {round_num}: {len(all_tasks)} tasks, {len(all_rollouts_raw)} raw rollouts")

    def assistant_char_len(row: dict[str, Any]) -> int:
        return sum(len(m.get("content") or "") for m in (row.get("messages") or []) if m.get("role") == "assistant")

    def count_401_422_errors(row: dict[str, Any]) -> int:
        cnt = 0
        for idx, m in enumerate(row.get("messages") or []):
            if m.get("role") in ("user", "tool") and idx >= 2 and ERR_401_422_RE.search(m.get("content") or ""):
                cnt += 1
        return cnt

    def count_python_error_turns(row: dict[str, Any]) -> int:
        cnt = 0
        for idx, m in enumerate(row.get("messages") or []):
            if m.get("role") in ("user", "tool") and idx >= 2:
                c = m.get("content") or ""
                has_py_bug = any(mk in c for mk in PYTHON_BUG_MARKERS)
                has_other_tb = (
                    ("Traceback (most recent call last):" in c or "ExecutionError:" in c)
                    and not ERR_401_422_RE.search(c)
                )
                if has_py_bug or has_other_tb:
                    cnt += 1
        return cnt

    def has_hardcoded_token_or_pl_gt20(row: dict[str, Any]) -> tuple[bool, bool, bool, bool]:
        has_tok = False
        has_jwt = False
        has_pl = False
        for m in row.get("messages") or []:
            if m.get("role") != "assistant":
                continue
            c = m.get("content") or ""
            if HARDCODED_TOKEN_RE.search(c):
                has_tok = True
            if HARDCODED_JWT_RE.search(c):
                has_jwt = True
            code_txt = "\n".join(cm.group(1) for cm in _FENCED_CODE_RE.finditer(strip_think_blocks(c)))
            if any(int(pm.group(1)) > 20 for pm in PAGE_LIMIT_RE.finditer(code_txt)):
                has_pl = True
        return (has_tok or has_pl), has_tok, has_jwt, has_pl

    def extract_think_stats(row: dict[str, Any]) -> dict[str, Any]:
        amsgs = [m for m in (row.get("messages") or []) if m.get("role") == "assistant"]
        unbal = 0
        lens: list[int] = []
        for m in amsgs:
            c = m.get("content") or ""
            if has_unbalanced_think_tags(c):
                unbal += 1
            blocks = extract_think_blocks(c)
            lens.append(sum(len(b) for b in blocks))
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

    def compute_reward(row: dict[str, Any]) -> tuple[float, dict[str, Any]]:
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
        n_401_422 = count_401_422_errors(row)
        n_py_err = count_python_error_turns(row)
        tok_or_pl, _has_tok, has_jwt, _has_pl = has_hardcoded_token_or_pl_gt20(row)

        # Hard <think> gate: unbalanced <think> or runaway single-turn think > MAX_TURN_THINK_CHARS -> reward 0.0
        is_valid_pass = (
            orig_pass and ts["unbal_think_turns"] == 0 and ts["max_turn_think_chars"] <= MAX_TURN_THINK_CHARS
        )
        if not is_valid_pass:
            return 0.0, {
                "passed": False,
                "orig_pass": orig_pass,
                "demoted_unbal": orig_pass and ts["unbal_think_turns"] > 0,
                "demoted_max_think": orig_pass and ts["max_turn_think_chars"] > MAX_TURN_THINK_CHARS,
                "num_401_422_errors": n_401_422,
                "num_python_error_turns": n_py_err,
                "has_jwt": has_jwt,
                "has_token_or_pl_gt20": tok_or_pl,
                "ts": ts,
            }

        if reward_mode == "binary":
            return 1.0, {
                "passed": True,
                "orig_pass": True,
                "demoted_unbal": False,
                "demoted_max_think": False,
                "irrelevant_asks": 0,
                "excess_turns": 0,
                "hygiene_flag": False,
                "num_401_422_errors": n_401_422,
                "num_python_error_turns": n_py_err,
                "has_jwt": has_jwt,
                "has_token_or_pl_gt20": tok_or_pl,
                "ts": ts,
            }

        ep_score = grade.get("episode_score") or {}
        num_irrelevant_asks = int(ep_score.get("num_irrelevant_asks", 0) or 0)
        amsgs = [m for m in (row.get("messages") or []) if m.get("role") == "assistant"]
        excess_turns = max(0, len(amsgs) - 20)

        hygiene_flag = False
        for m in amsgs:
            c = m.get("content") or ""
            if has_unbalanced_think_tags(c) or count_code_blocks(c) == 0 or "[THINK]" in c or "[/THINK]" in c:
                hygiene_flag = True
                break

        raw_r = (
            1.0
            - 0.10 * num_irrelevant_asks
            - 0.015 * excess_turns
            - (0.10 if hygiene_flag else 0.0)
            - 0.05 * n_401_422
            - 0.03 * max(0, n_py_err - 1)
            - (0.05 if tok_or_pl else 0.0)
            - 0.05 * ts["n_think_gt4500"]
        )
        clamped_r = round(max(SHAPED_REWARD_FLOOR, min(1.00, raw_r)), 6)
        return clamped_r, {
            "passed": True,
            "orig_pass": True,
            "demoted_unbal": False,
            "demoted_max_think": False,
            "irrelevant_asks": num_irrelevant_asks,
            "excess_turns": excess_turns,
            "hygiene_flag": hygiene_flag,
            "num_401_422_errors": n_401_422,
            "num_python_error_turns": n_py_err,
            "has_jwt": has_jwt,
            "has_token_or_pl_gt20": tok_or_pl,
            "ts": ts,
        }

    # Rescore all raw rollouts
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    raw_orig_passes: Counter[str] = Counter()
    raw_valid_passes: Counter[str] = Counter()
    demoted_unbal = 0
    demoted_max5000 = 0
    raw_py_err_pass_turns = 0
    raw_401_422_pass_turns = 0

    for r in all_rollouts_raw:
        rc = dict(r)
        new_r, diag = compute_reward(rc)
        rc["reward"] = new_r
        if isinstance(rc.get("grade"), dict):
            rc["grade"] = dict(rc["grade"])
            rc["grade"]["reward"] = new_r
        tid = str(rc["task_id"])
        if diag["orig_pass"]:
            raw_orig_passes[tid] += 1
        if diag["passed"]:
            raw_valid_passes[tid] += 1
            raw_py_err_pass_turns += diag["num_python_error_turns"]
            raw_401_422_pass_turns += diag["num_401_422_errors"]
        if diag["demoted_unbal"]:
            demoted_unbal += 1
        if diag["demoted_max_think"]:
            demoted_max5000 += 1
        by_task[tid].append(rc)

    for tid in by_task:
        by_task[tid].sort(key=lambda x: x["attempt"])
        if reward_mode == "shaped":
            pass_rows = [x for x in by_task[tid] if float(x["reward"]) > 0.0]
            k_pass = len(pass_rows)
            n_grp = len(by_task[tid])
            if 0 < k_pass < n_grp:
                gm_grp = statistics.mean(float(x["reward"]) for x in by_task[tid])
                if not all(float(x["reward"]) > gm_grp + 1e-9 for x in pass_rows):
                    safe_floor = min(0.99, max(SHAPED_REWARD_FLOOR, (k_pass - 1) / max(1, n_grp - 1) + 0.02))
                    lo = min(float(x["reward"]) for x in pass_rows)
                    hi = max(float(x["reward"]) for x in pass_rows)
                    span = hi - lo
                    for x in pass_rows:
                        old_r = float(x["reward"])
                        new_r = round(safe_floor + (1.0 - safe_floor) * ((old_r - lo) / span), 6) if span > 1e-12 else 1.0
                        x["reward"] = new_r
                        if isinstance(x.get("grade"), dict):
                            x["grade"]["reward"] = new_r

    # Compute raw Pass@1, Pass@4, Pass@8 across all tasks (overall + per-category)
    raw_pass1_vals = []
    raw_pass4_vals = []
    raw_pass8_vals = []
    per_cat_pass = defaultdict(lambda: {"n_tasks": 0, "p1": [], "p4": [], "p8": [], "zero8": 0, "partial": 0, "all8": 0})
    zero_8_cnt = partial_cnt = all_8_cnt = 0
    for t in all_tasks:
        tid = str(t["task_id"])
        cat = str(t["category"])
        grp = by_task[tid]
        n = len(grp)
        c = raw_orig_passes[tid]
        p1 = pass_at_k(n, c, 1)
        p4 = pass_at_k(n, c, 4)
        p8 = pass_at_k(n, c, 8)
        raw_pass1_vals.append(p1)
        raw_pass4_vals.append(p4)
        raw_pass8_vals.append(p8)
        per_cat_pass[cat]["n_tasks"] += 1
        per_cat_pass[cat]["p1"].append(p1)
        per_cat_pass[cat]["p4"].append(p4)
        per_cat_pass[cat]["p8"].append(p8)
        if c == 0:
            zero_8_cnt += 1
            per_cat_pass[cat]["zero8"] += 1
        elif c == n:
            all_8_cnt += 1
            per_cat_pass[cat]["all8"] += 1
        else:
            partial_cnt += 1
            per_cat_pass[cat]["partial"] += 1

    raw_pass_summary = {
        "n_tasks": len(all_tasks),
        "total_rollouts": len(all_rollouts_raw),
        "orig_pass_rollouts": sum(raw_orig_passes.values()),
        "valid_pass_rollouts": sum(raw_valid_passes.values()),
        "demoted_unbal_think": demoted_unbal,
        "demoted_max_think_gt5000": demoted_max5000,
        "pass_at_1": round(statistics.mean(raw_pass1_vals), 4),
        "pass_at_4": round(statistics.mean(raw_pass4_vals), 4),
        "pass_at_8": round(statistics.mean(raw_pass8_vals), 4),
        "tasks_0_of_8": zero_8_cnt,
        "tasks_1_to_7_of_8": partial_cnt,
        "tasks_8_of_8": all_8_cnt,
        "raw_py_err_pass_turns": raw_py_err_pass_turns,
        "raw_401_422_pass_turns": raw_401_422_pass_turns,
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
            for cat, d in sorted(per_cat_pass.items())
        },
    }
    log(
        f"Round {round_num} Raw Rollout Pass Trajectory: "
        f"Pass@1={raw_pass_summary['pass_at_1']:.4f} "
        f"Pass@4={raw_pass_summary['pass_at_4']:.4f} "
        f"Pass@8={raw_pass_summary['pass_at_8']:.4f} "
        f"(0/8={zero_8_cnt}, 1-7/8={partial_cnt}, 8/8={all_8_cnt})"
    )

    def grp_stats(t: dict[str, Any]) -> dict[str, Any]:
        grp = by_task[str(t["task_id"])]
        rews = [float(x["reward"]) for x in grp]
        grp_mean = statistics.mean(rews)
        n_err = sum(1 for x in grp if x.get("error"))
        p_ch = [assistant_char_len(x) for x in grp if float(x["reward"]) > 0.0]
        f_ch = [assistant_char_len(x) for x in grp if float(x["reward"]) == 0.0]
        partial = bool(p_ch and f_ch)
        all8 = len(p_ch) == len(grp) and len(grp) > 0
        ratio = (statistics.mean(f_ch) / statistics.mean(p_ch)) if partial else 0.0
        max_f = max(f_ch) if f_ch else 0
        max_p = max(p_ch) if p_ch else 0
        pos_adv_jwt = any(
            float(x["reward"]) > grp_mean + 1e-9 and has_hardcoded_token_or_pl_gt20(x)[2]
            for x in grp
        )
        bracket_leak = any(
            ("[THINK]" in (m.get("content") or "") or "[/THINK]" in (m.get("content") or ""))
            for x in grp
            for m in (x.get("messages") or [])
            if m.get("role") == "assistant"
        )
        pos_thinks = [
            extract_think_stats(x)["avg_think_chars"]
            for x in grp
            if float(x["reward"]) > grp_mean + 1e-9
        ]
        neg_thinks = [
            extract_think_stats(x)["avg_think_chars"]
            for x in grp
            if float(x["reward"]) < grp_mean - 1e-9
        ]
        think_ratio = (
            (statistics.mean(pos_thinks) / max(1.0, statistics.mean(neg_thinks)))
            if (pos_thinks and neg_thinks)
            else 0.0
        )
        return {
            "n_errors": n_err,
            "n_rollouts": len(grp),
            "std": statistics.pstdev(rews) if len(rews) > 1 else 0.0,
            "partial": partial,
            "all8": all8,
            "ratio": ratio,
            "think_ratio": think_ratio,
            "max_f": max_f,
            "max_p": max_p,
            "pos_adv_jwt": pos_adv_jwt,
            "bracket_leak": bracket_leak,
        }

    # Dynamic Sampling (ProRL): strictly drop 0/8 and 8/8 by binary pass count (1 <= n_orig_pass <= n - 1).
    partial_kept: list[dict[str, Any]] = []
    dropped_log: list[dict[str, Any]] = []

    for t in all_tasks:
        gs = grp_stats(t)
        tid = str(t["task_id"])
        cat = str(t["category"])
        n_orig = raw_orig_passes[tid]
        n_valid = raw_valid_passes[tid]
        if gs["n_rollouts"] < 2:
            dropped_log.append({"task_id": tid, "category": cat, "reason": f"n_rollouts={gs['n_rollouts']}"})
            continue
        if gs["n_errors"] > 0:
            dropped_log.append({"task_id": tid, "category": cat, "reason": f"n_errors={gs['n_errors']}"})
            continue
        if n_orig == 0 or n_orig == gs["n_rollouts"]:
            dropped_log.append({"task_id": tid, "category": cat, "reason": f"non_partial_orig_pass_{n_orig}_of_{gs['n_rollouts']}"})
            continue
        if n_valid == 0 or n_valid == gs["n_rollouts"]:
            dropped_log.append({"task_id": tid, "category": cat, "reason": f"non_partial_valid_pass_{n_valid}_of_{gs['n_rollouts']}"})
            continue
        if gs["std"] <= 1e-6:
            dropped_log.append({"task_id": tid, "category": cat, "reason": "degenerate_std<=1e-6"})
            continue
        if gs["max_f"] > MAX_FAIL_ASST_CHARS or gs["max_p"] > MAX_PASS_ASST_CHARS:
            dropped_log.append({
                "task_id": tid,
                "category": cat,
                "reason": f"char_outlier(max_f={gs['max_f']},max_p={gs['max_p']})",
            })
            continue
        if gs["pos_adv_jwt"]:
            dropped_log.append({"task_id": tid, "category": cat, "reason": "pos_adv_hardcoded_jwt"})
            continue
        if gs["bracket_leak"]:
            dropped_log.append({"task_id": tid, "category": cat, "reason": "bracket_think_leak"})
            continue

        partial_kept.append(t)

    pooled_tasks = list(partial_kept)
    added_all8 = 0

    def compute_metrics(tasks_subset: list[dict[str, Any]]) -> dict[str, Any]:
        pass_chars: list[int] = []
        fail_chars: list[int] = []
        pos_turn_thinks: list[int] = []
        neg_turn_thinks: list[int] = []
        pos_ep_thinks: list[float] = []
        neg_ep_thinks: list[float] = []
        pos_unbal = neg_unbal = 0
        pos_jwt = 0
        bracket_leaks = 0
        errors = 0
        degen = 0
        non_bin = 0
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
                ts = extract_think_stats(x)
                _, _, has_jwt, _ = has_hardcoded_token_or_pl_gt20(x)
                if rew > 0.0:
                    pass_chars.append(ac)
                    if rew < 1.0:
                        non_bin += 1
                else:
                    fail_chars.append(ac)
                if rew > gm + 1e-9:
                    pos_unbal += ts["unbal_think_turns"]
                    pos_turn_thinks.extend(ts["turn_think_lens"])
                    pos_ep_thinks.append(ts["avg_think_chars"])
                    if has_jwt:
                        pos_jwt += 1
                elif rew < gm - 1e-9:
                    neg_unbal += ts["unbal_think_turns"]
                    neg_turn_thinks.extend(ts["turn_think_lens"])
                    neg_ep_thinks.append(ts["avg_think_chars"])
                for m in x.get("messages") or []:
                    if m.get("role") == "assistant":
                        c = m.get("content") or ""
                        if "[THINK]" in c or "[/THINK]" in c:
                            bracket_leaks += 1
        p_mean = statistics.mean(pass_chars) if pass_chars else 1.0
        f_mean = statistics.mean(fail_chars) if fail_chars else 0.0
        pt_mean = statistics.mean(pos_turn_thinks) if pos_turn_thinks else 0.0
        nt_mean = statistics.mean(neg_turn_thinks) if neg_turn_thinks else 1.0
        pe_mean = statistics.mean(pos_ep_thinks) if pos_ep_thinks else 0.0
        ne_mean = statistics.mean(neg_ep_thinks) if neg_ep_thinks else 1.0
        return {
            "groups": len(tasks_subset),
            "rollouts": sum(len(by_task[str(t["task_id"])]) for t in tasks_subset),
            "degenerate_groups": degen,
            "errors": errors,
            "non_binary_pass_count": non_bin,
            "pass_chars_mean": round(p_mean, 2),
            "fail_chars_mean": round(f_mean, 2),
            "fail_pass_char_ratio": round(f_mean / p_mean, 6) if fail_chars else 0.0,
            "max_pass_chars": max(pass_chars) if pass_chars else 0,
            "max_fail_chars": max(fail_chars) if fail_chars else 0,
            "pos_adv_unbal_think_turns": pos_unbal,
            "neg_adv_unbal_think_turns": neg_unbal,
            "pos_adv_turn_avg_think_chars": round(pt_mean, 2),
            "neg_adv_turn_avg_think_chars": round(nt_mean, 2),
            "pos_neg_turn_avg_think_ratio": round(pt_mean / max(1e-6, nt_mean), 6),
            "pos_adv_ep_avg_think_chars": round(pe_mean, 2),
            "neg_adv_ep_avg_think_chars": round(ne_mean, 2),
            "pos_neg_ep_avg_think_ratio": round(pe_mean / max(1e-6, ne_mean), 6),
            "bracket_leaks": bracket_leaks,
            "pos_adv_hardcoded_jwt_rollouts": pos_jwt,
        }

    # Neutral anti-bloat trim: drop only extreme outlier groups if anti-bloat ceilings are breached.
    trimmed_for_guardrail: list[dict[str, Any]] = []
    metrics = compute_metrics(pooled_tasks)
    while len(pooled_tasks) > 16 and (
        metrics["fail_pass_char_ratio"] > MAX_FAIL_PASS_CHAR_RATIO
        or metrics["pos_neg_turn_avg_think_ratio"] > MAX_POS_NEG_AVG_THINK_RATIO
        or metrics["pos_adv_turn_avg_think_chars"] > MAX_POS_ADV_TURN_AVG_THINK_CHARS
    ):
        if metrics["fail_pass_char_ratio"] > MAX_FAIL_PASS_CHAR_RATIO:
            worst = max(pooled_tasks, key=lambda t: grp_stats(t)["ratio"])
            reason = f"guardrail_trim_fail_pass_ratio({grp_stats(worst)['ratio']:.3f})"
        elif metrics["pos_adv_turn_avg_think_chars"] > MAX_POS_ADV_TURN_AVG_THINK_CHARS:
            worst = max(pooled_tasks, key=lambda t: compute_metrics([t])["pos_adv_turn_avg_think_chars"])
            reason = "guardrail_trim_pos_think_chars"
        else:
            worst = max(pooled_tasks, key=lambda t: grp_stats(t)["think_ratio"])
            reason = f"guardrail_trim_think_ratio({grp_stats(worst)['think_ratio']:.3f})"
        pooled_tasks.remove(worst)
        trimmed_for_guardrail.append({"task_id": worst["task_id"], "category": worst["category"], "reason": reason})
        log(f"Guardrail trim: dropped {worst['task_id']} ({reason}); remaining={len(pooled_tasks)}")
        metrics = compute_metrics(pooled_tasks)

    # Shuffle deterministically
    rng = random.Random(42 + round_num)
    rng.shuffle(pooled_tasks)

    # Hard Guardrail Assertions (MUST PASS before training!)
    assert len(pooled_tasks) >= 16, f"Too few non-degenerate groups kept: {len(pooled_tasks)}"
    assert metrics["degenerate_groups"] == 0, f"Degenerate groups found: {metrics['degenerate_groups']}"
    assert metrics["errors"] == 0, f"Errored rollouts found: {metrics['errors']}"
    assert metrics["pos_adv_unbal_think_turns"] == 0, f"POS_ADV unbalanced <think>: {metrics['pos_adv_unbal_think_turns']}"
    assert metrics["pos_neg_turn_avg_think_ratio"] <= MAX_POS_NEG_AVG_THINK_RATIO, (
        f"POS/NEG turn avg_think ratio {metrics['pos_neg_turn_avg_think_ratio']} > {MAX_POS_NEG_AVG_THINK_RATIO}"
    )
    assert metrics["pos_adv_turn_avg_think_chars"] <= MAX_POS_ADV_TURN_AVG_THINK_CHARS, (
        f"POS_ADV turn avg_think chars {metrics['pos_adv_turn_avg_think_chars']} > {MAX_POS_ADV_TURN_AVG_THINK_CHARS}"
    )
    assert metrics["fail_pass_char_ratio"] <= MAX_FAIL_PASS_CHAR_RATIO, (
        f"fail/pass char ratio {metrics['fail_pass_char_ratio']} > {MAX_FAIL_PASS_CHAR_RATIO}"
    )
    assert metrics["bracket_leaks"] == 0, f"[THINK] bracket leaks: {metrics['bracket_leaks']}"
    assert metrics["pos_adv_hardcoded_jwt_rollouts"] == 0, (
        f"Hardcoded JWTs in POS_ADV: {metrics['pos_adv_hardcoded_jwt_rollouts']}"
    )
    for t in pooled_tasks:
        rews = [float(x["reward"]) for x in by_task[str(t["task_id"])]]
        gm = statistics.mean(rews)
        assert all(r > gm + 1e-9 for r in rews if r > 0.0), f"Non-positive pass advantage in {t['task_id']}: {rews}"

    pooled_rollouts: list[dict[str, Any]] = []
    for t in pooled_tasks:
        pooled_rollouts.extend(by_task[str(t["task_id"])])

    tids = [str(t["task_id"]) for t in pooled_tasks]
    rows, build_dropped = build_rows(pooled_rollouts, tids, binarize_at=None)
    assert len(rows) == len(pooled_tasks), f"build_rows returned {len(rows)} != {len(pooled_tasks)}"
    assert build_dropped["errored_attempts"] == 0, f"build_rows dropped attempts: {build_dropped}"
    assert all(max(r["rewards"]) > min(r["rewards"]) for r in rows), "Degenerate row in rows.jsonl!"

    write_jsonl(out_dir / "selected_tasks.jsonl", pooled_tasks)
    write_jsonl(out_dir / "selected_rollouts.jsonl", pooled_rollouts)
    write_jsonl(out_dir / "rows.jsonl", rows)

    summary = {
        "round": round_num,
        "policy_checkpoint": str(PRORL_CKPT_ROOT / f"round_{round_num - 1}_merged"),
        "raw_pass_summary": raw_pass_summary,
        "dynamic_sampling": {
            "partial_kept_initial": len(partial_kept),
            "all8_added": added_all8,
            "trimmed_for_guardrail": len(trimmed_for_guardrail),
            "final_groups": len(pooled_tasks),
            "final_rows": len(rows),
            "final_rollouts": len(pooled_rollouts),
            "category_counts": dict(sorted(Counter(str(t["category"]) for t in pooled_tasks).items())),
            "dropped_count": len(dropped_log),
            "dropped_reasons": dict(sorted(Counter(d["reason"].split("(")[0] for d in dropped_log).items())),
            "trimmed_groups": trimmed_for_guardrail,
        },
        "final_metrics": metrics,
        "guardrails_passed": True,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"Round {round_num} GUARDRAILS PASSED! Kept {len(rows)} groups ({len(pooled_rollouts)} rollouts). Metrics: {json.dumps(metrics)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--reward-mode", choices=("binary", "shaped"), default="binary")
    args = parser.parse_args()
    k = args.round

    t0 = time.time()
    token = os.environ["HF_TOKEN"]
    assert os.environ.get("NEBIUS_API_KEY"), "NEBIUS_API_KEY secret must be set!"
    api = HfApi(token=token)

    round_dir = BUCKET_ROOT / "prorl_v3_4" / f"round_{k}"
    tasks_path = BUCKET_ROOT / "prorl_v3_4" / "tasks" / f"round_{k}.jsonl"
    for d in (WORK, FORK_DIR, round_dir):
        d.mkdir(parents=True, exist_ok=True)
    assert tasks_path.is_file(), f"Missing round tasks file on bucket: {tasks_path}"

    log(f"=== ProRL v3.4 Round {k} Rollouts (1x H200, workers={args.workers}) ===")
    extract_fork_code(token, FORK_DIR)

    # Overlap lightweight rollout venv build with Round-0 merge + vLLM startup
    venv_res: dict[str, Any] = {}

    def _build_venv() -> None:
        try:
            venv_res["vpy"] = setup_rollout_venv(FORK_DIR)
        except Exception as exc:
            venv_res["err"] = exc

    venv_thread = threading.Thread(target=_build_venv, daemon=False)
    venv_thread.start()

    ckpt_dir, local_ready = ensure_round_k_merged(k - 1, token, WORK)
    if local_ready is not None:
        local_ckpt = local_ready
    else:
        local_ckpt = stage_checkpoint_locally(ckpt_dir, WORK / f"round_{k - 1}_local")

    log(f"=== Starting localhost vLLM serving {local_ckpt} as 'base' (parsers OFF) ===")
    vllm_log = round_dir / "vllm_rollout.log"
    vllm_cmd = [
        "vllm",
        "serve",
        str(local_ckpt),
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--config-format",
        "mistral",
        "--tokenizer-mode",
        "mistral",
        "--max-model-len",
        "131072",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-prefix-caching",
        "--served-model-name",
        "base",
    ]
    log("vLLM CMD: " + " ".join(vllm_cmd))
    vllm_env = os.environ.copy()
    vllm_env["VLLM_SERVER_DEV_MODE"] = "0"
    vllm_fh = vllm_log.open("w", encoding="utf-8")
    vllm_proc = subprocess.Popen(vllm_cmd, env=vllm_env, stdout=vllm_fh, stderr=subprocess.STDOUT)

    try:
        wait_for_vllm("http://127.0.0.1:8000/v1", "base", vllm_proc, timeout_s=600)
        venv_thread.join()
        if "err" in venv_res:
            raise venv_res["err"]
        vpy = venv_res["vpy"]

        log("=== Running mandatory 1-turn smoke curl ===")
        run_smoke_curl("http://127.0.0.1:8000/v1", "base", FORK_DIR, round_dir / "smoke.json")

        log(f"=== Collecting 60 tasks x 8 rollouts = 480 episodes (workers={args.workers}) ===")
        eval_root = WORK / f"eval_root_r{k}"
        bucket_eval_root = round_dir / "eval_root"
        # Restore any previously synced episodes.jsonl for seamless --resume across retries
        if bucket_eval_root.is_dir():
            restored = 0
            for ep_src in bucket_eval_root.glob("seed_*/eval_v2_base/episodes.jsonl"):
                rel = ep_src.relative_to(bucket_eval_root)
                ep_dst = eval_root / rel
                ep_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ep_src, ep_dst)
                restored += sum(1 for ln in ep_dst.read_text(encoding="utf-8").splitlines() if ln.strip())
            if restored:
                log(f"Restored {restored} previously completed episodes from {bucket_eval_root} for --resume!")

        kept_out = round_dir / "kept_tasks.jsonl"
        rollout_log = round_dir / "rollout.log"
        roll_env = os.environ.copy()
        roll_env["PYTHONPATH"] = str(FORK_DIR)
        roll_env["APPWORLD_RAM_BUDGET_FRACTION"] = "0.70"

        def _count_and_sync_episodes(do_sync: bool) -> int:
            total = 0
            for ep_p in sorted(eval_root.glob("seed_*/eval_v2_base/episodes.jsonl")):
                try:
                    lines = [ln for ln in ep_p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                    total += len(lines)
                    if do_sync and lines:
                        rel = ep_p.relative_to(eval_root)
                        bdst = bucket_eval_root / rel
                        bdst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(ep_p, bdst)
                except Exception:
                    pass
            return total

        stop_mon = threading.Event()
        t_roll = time.time()

        def _monitor_progress() -> None:
            tick = 0
            while not stop_mon.wait(30.0):
                tick += 1
                done = _count_and_sync_episodes(do_sync=(tick % 2 == 0))
                el_min = max(1e-3, (time.time() - t_roll) / 60.0)
                rate = done / el_min
                eta = (480 - done) / rate if rate > 0.1 else 99.9
                log(f"[PROGRESS r{k}] {done}/480 episodes ({rate:.1f} ep/min, elapsed={el_min:.1f}m, ETA={eta:.1f}m)")

        mon_thread = threading.Thread(target=_monitor_progress, daemon=True)
        mon_thread.start()

        cmd = [
            str(vpy),
            str(FORK_DIR / "projects" / "appworld_ul" / "scripts" / "sort_grpo_tasks.py"),
            "--suite",
            "compiled",
            "--tasks",
            str(tasks_path),
            "--output",
            str(kept_out),
            "--eval-root",
            str(eval_root),
            "--policy-base-url",
            "http://127.0.0.1:8000/v1",
            "--policy-model",
            "base",
            "--user-sim-provider",
            "nebius",
            "--attempts",
            "8",
            "--max-workers",
            str(args.workers),
            "--policy-max-tokens",
            "4096",
            "--policy-keep-think-history",
            "--budget-cap-usd",
            "1.50",
            "--resume",
        ]
        log("ROLLOUT CMD: " + " ".join(cmd))
        try:
            with rollout_log.open("w", encoding="utf-8") as fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(FORK_DIR),
                    env=roll_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    fh.write(line)
                rc = proc.wait()
        finally:
            stop_mon.set()
            mon_thread.join(timeout=5)
            _count_and_sync_episodes(do_sync=True)
        if rc != 0:
            raise RuntimeError(f"sort_grpo_tasks.py failed with rc={rc}")
        log(f"Rollout collection finished in {time.time() - t_roll:.1f}s")
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()
        vllm_fh.close()
        if venv_thread.is_alive():
            venv_thread.join(timeout=10)

    raw_rollouts_path = round_dir / "kept_tasks.rollouts.jsonl"
    assert raw_rollouts_path.is_file(), f"Missing raw rollouts file: {raw_rollouts_path}"

    log(f"=== Rescoring & Building Round {k} GRPO rows.jsonl + Guardrail Verification ===")
    summary = build_round_grpo_dataset(
        round_num=k,
        tasks_path=tasks_path,
        rollouts_path=raw_rollouts_path,
        out_dir=round_dir,
        fork_dir=FORK_DIR,
        reward_mode=args.reward_mode,
    )

    # Mirror summary.json and rows.jsonl to HF dataset repo for durability & local inspection
    for fname in ("summary.json", "rows.jsonl", "smoke.json"):
        fp = round_dir / fname
        if fp.is_file():
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=f"v3_2_v3_3/prorl_v3_4/round_{k}/{fname}",
                repo_id=TRAIN_REPO,
                repo_type="dataset",
                commit_message=f"Upload prorl_v3_4 round_{k} {fname}",
            )
    log(
        f"ROUND {k} ROLLOUT + BUILD COMPLETE in {time.time() - t0:.1f}s! "
        f"rows={summary['dynamic_sampling']['final_rows']} "
        f"Pass@1={summary['raw_pass_summary']['pass_at_1']} "
        f"Pass@8={summary['raw_pass_summary']['pass_at_8']}"
    )


if __name__ == "__main__":
    main()
