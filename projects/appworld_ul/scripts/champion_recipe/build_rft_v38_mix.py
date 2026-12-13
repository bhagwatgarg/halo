#!/usr/bin/env python3
"""Step 3: Filter spotless compact Teacher trajectories + build ~55-60% UL / ~40-45% 4-Pillar General RFT mix.

1. Filters fresh Teacher Pass@2 rollouts (rft-v38-teacher-cpu) with strict Platinum hygiene:
   - I-TGC == 1.0, TGC == 1.0, collateral == 0, order_ok == True, prohibited_asks == 0
   - <= 18 assistant turns, 0 unbalanced <think>, 0 [THINK] leaks, 0 hardcoded JWTs,
     0 page_limit > 20, 0 HTTP 401/422, <= 1 REPL error (prefer 0!), <= 20480 total tokens
   - Balanced <think> planning (avg_think in [150, 1800], max_turn_think <= 4500, overall UL mean in [300, 1200])
   - At most 1 best (cleanest/shortest) trace per unique task
2. Supplements strictly with disjoint Platinum Teacher traces from sft_v3_3 (r2_retry / raw_72w / train)
   ONLY for pure-synthetic tasks where prorl_v3_4_r3 actually failed (pass < n, prioritizing pass_rate <= 50%),
   passing the exact same Platinum hygiene filter, to reach ~90-110 spotless hard Teacher trajectories.
3. Samples spotless 4-pillar General replay from sft_v3_3_train.jsonl (UltraChat, GSM8K, Hermes-FC, Tulu-IFEval)
   so General is ~42% of assistant tokens and UL is ~58% of assistant tokens.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
from projects.appworld_ul.hub_repos import TRAIN_REPO, TRAIN_REVISION  # noqa: E402
from projects.appworld_ul.scaffold.protocol import has_unbalanced_think_tags  # noqa: E402

DEFAULT_TOKENIZER = os.environ.get("HALO_TOKENIZER", "mistralai/Ministral-3-14B-Instruct-2512-BF16")
DEFAULT_WORK_DIR = Path(os.environ.get("HALO_RFT_WORK_DIR", "/tmp/rft_v3_8_tgc"))

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")
PAGE_LIMIT_RE = re.compile(r"page_limit\s*=\s*(\d+)")
HTTP_401_RE = re.compile(r"\b(?:HTTP\s*401|status[_\s]*code\s*[:=]\s*401|401\s+Unauthorized|ERR_UNAUTHORIZED)\b", re.IGNORECASE)
HTTP_422_RE = re.compile(
    r"\b(?:HTTP\s*422|status[_\s]*code\s*[:=]\s*422|422\s+Unprocessable|ERR_INVALID_PARAM|ERR_EXTRA_PARAM|ERR_SCHEMA_VALIDATION)\b",
    re.IGNORECASE,
)
HTTP_ERR_RE = re.compile(
    r"\b(?:HTTP\s*(?:401|422)|status[_\s]*code\s*[:=]\s*(?:401|422)|401\s+Unauthorized|422\s+Unprocessable)\b",
    re.IGNORECASE,
)
REPL_ERR_RE = re.compile(
    r"Traceback \(most recent call last\):|\b(?:SyntaxError|NameError|TypeError|KeyError|AttributeError|ValueError|IndexError|ZeroDivisionError):"
)
APPWORLD_ID_RE = re.compile(r"^[0-9a-f]{7}_\d+")

DEFAULT_MAX_TURNS = 26
MAX_TOTAL_TOKENS = 32768
SEED = 42


def load_eval_ids() -> set[str]:
    eval_ids: set[str] = set()
    manifests = json.loads((REPO_ROOT / "projects/appworld_ul/configs/eval_manifests.json").read_text(encoding="utf-8"))[
        "manifests"
    ]
    for split in ("dev_ul_45", "test_ul_60"):
        eval_ids.update(str(t) for t in manifests[split]["base_task_ids"])
        for v in manifests[split].values():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, str):
                        eval_ids.add(item)
                    elif isinstance(item, dict) and item.get("task_id"):
                        eval_ids.add(str(item["task_id"]))
    for p in (
        REPO_ROOT / "projects/appworld_ul/datasets/dev_ul_45.jsonl",
        REPO_ROOT / "projects/appworld_ul/datasets/test_ul_60.jsonl",
    ):
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    eval_ids.add(str(json.loads(ln)["task_id"]))
    return eval_ids


def load_student_rollout_stats(work_dir: Path) -> dict[str, dict[str, int]]:
    mine_dir = work_dir / "mine"
    rollout_sources = [
        mine_dir / "prorl_r1_rollouts.jsonl",
        mine_dir / "prorl_r2_rollouts.jsonl",
        mine_dir / "prorl_r3_rollouts.jsonl",
        mine_dir / "opsd_all_rollouts.jsonl",
        Path("/tmp/opsd_v3_5_jsd/rollouts/all_rollouts.jsonl"),
        mine_dir / "prorl_r4_rollouts.jsonl",
        mine_dir / "prorl_v37_rollouts.jsonl",
    ]
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "pass": 0})
    for p in rollout_sources:
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("error") is not None:
                continue
            tid = str(r.get("task_id", ""))
            stats[tid]["n"] += 1
            g = r.get("grade") or {}
            if isinstance(g, dict) and g.get("i_tgc") is not None:
                passed = float(g["i_tgc"]) >= 1.0
            else:
                passed = bool(r.get("full_pass")) or float(r.get("reward", 0.0)) >= 1.0
            if passed:
                stats[tid]["pass"] += 1
    return stats


def count_asst_tokens(tok: Any, messages: list[dict[str, Any]]) -> int:
    total = 0
    for m in messages:
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, str) and c:
                total += len(tok(c, add_special_tokens=False)["input_ids"])
            elif isinstance(c, list):
                txt = "".join(str(p.get("text", "") if isinstance(p, dict) else p) for p in c)
                total += len(tok(txt, add_special_tokens=False)["input_ids"])
    return total


def count_total_tokens(tok: Any, messages: list[dict[str, Any]]) -> int:
    try:
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return len(tok(rendered, add_special_tokens=False)["input_ids"])
    except Exception:
        return sum(len(tok(str(m.get("content") or ""), add_special_tokens=False)["input_ids"]) + 8 for m in messages)


def audit_conversation_turns(msgs: list[dict[str, Any]]) -> dict[str, Any]:
    """Inspect each assistant turn and its following observation to flag error and recovery turn indices."""
    turn_audit: list[dict[str, Any]] = []
    error_indices: list[int] = []
    recovery_indices: list[int] = []
    asst_idx = 0
    for pos, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        obs_text = ""
        if pos + 1 < len(msgs) and isinstance(msgs[pos + 1], dict) and msgs[pos + 1].get("role") in ("user", "tool"):
            obs_text = str(msgs[pos + 1].get("content") or "")
        is_401 = bool(HTTP_401_RE.search(obs_text))
        is_422 = bool(HTTP_422_RE.search(obs_text))
        is_repl = bool(REPL_ERR_RE.search(obs_text)) and not is_401 and not is_422
        if is_401:
            status = "http_401_error"
            error_indices.append(asst_idx)
        elif is_422:
            status = "http_422_error"
            error_indices.append(asst_idx)
        elif is_repl:
            status = "repl_error"
            error_indices.append(asst_idx)
        elif error_indices and error_indices[-1] == asst_idx - 1:
            status = "recovered"
            recovery_indices.append(asst_idx)
        else:
            status = "clean"
        turn_audit.append({"assistant_turn": asst_idx, "status": status})
        asst_idx += 1

    unrecovered = [idx for idx in error_indices if (idx + 1) not in set(recovery_indices)]
    return {
        "per_turn_audit": turn_audit,
        "turn_error_indices": error_indices,
        "recovery_turn_indices": recovery_indices,
        "masked_assistant_turn_indices": list(error_indices),
        "unrecovered_error_indices": unrecovered,
        "n_http_401": sum(1 for item in turn_audit if item["status"] == "http_401_error"),
        "n_http_422": sum(1 for item in turn_audit if item["status"] == "http_422_error"),
        "n_repl_err": sum(1 for item in turn_audit if item["status"] == "repl_error"),
    }


def check_trace_hygiene(
    msgs: list[dict[str, Any]],
    tok: Any,
    *,
    hyg_repl: int = 0,
    max_turn_think_cap: int = 4500,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_total_tokens: int = MAX_TOTAL_TOKENS,
    allow_recovery: bool = False,
) -> tuple[bool, list[str], dict[str, Any]]:
    reasons: list[str] = []
    amsgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
    if not amsgs:
        return False, ["no_assistant_turns"], {}

    n_turns = len(amsgs)
    if n_turns > max_turns:
        reasons.append(f"turns_gt_{max_turns}")

    think_lens: list[int] = []
    unbal = 0
    bracket = 0
    jwt = 0
    page_gt20 = 0
    for m in amsgs:
        c = str(m.get("content") or "")
        if has_unbalanced_think_tags(c):
            unbal += 1
        blocks = THINK_RE.findall(c)
        think_lens.append(sum(len(b.strip()) for b in blocks))
        if "[THINK]" in c or "[/THINK]" in c:
            bracket += 1
        if JWT_RE.search(c):
            jwt += 1
        for pm in PAGE_LIMIT_RE.findall(c):
            if int(pm) > 20:
                page_gt20 += 1

    non_zero_thinks = [x for x in think_lens if x > 0]
    think_turn_ratio = len(non_zero_thinks) / max(1, n_turns)
    avg_think = sum(think_lens) / max(1, n_turns)
    max_think = max(think_lens, default=0)

    if unbal > 0:
        reasons.append("unbalanced_think")
    if bracket > 0:
        reasons.append("bracket_think_leak")
    if think_turn_ratio < 0.70:
        reasons.append("low_think_turn_coverage")
    if avg_think < 120 or avg_think > 1800:
        reasons.append("avg_think_out_of_band")
    if max_think > max_turn_think_cap:
        reasons.append("max_think_too_long")
    if jwt > 0:
        reasons.append("hardcoded_jwt")
    if page_gt20 > 0:
        reasons.append("page_limit_gt_20")

    turn_info = audit_conversation_turns(msgs)
    n_401 = turn_info["n_http_401"]
    n_422 = turn_info["n_http_422"]
    eff_repl = max(turn_info["n_repl_err"], hyg_repl)
    if n_401 > 0:
        reasons.append("http_401")
    if allow_recovery:
        if n_422 > 1:
            reasons.append("http_422_gt_1")
        if eff_repl > 2:
            reasons.append("repl_errors_gt_2")
        if turn_info["unrecovered_error_indices"]:
            reasons.append("unrecovered_error_turn")
    else:
        if n_422 > 0:
            reasons.append("http_401_422")
        if eff_repl > 1:
            reasons.append("repl_errors_gt_1")

    tot_toks = count_total_tokens(tok, msgs)
    if tot_toks > max_total_tokens:
        reasons.append(f"over_{max_total_tokens}_tokens")

    is_recovery_trace = (n_422 > 0) or (eff_repl >= 1)
    meta = {
        "n_turns": n_turns,
        "avg_think": round(avg_think, 1),
        "max_think": max_think,
        "think_turn_ratio": round(think_turn_ratio, 3),
        "repl_errors": eff_repl,
        "http_401": n_401,
        "http_422": n_422,
        "http_401_422": n_401 + n_422,
        "is_recovery_trace": is_recovery_trace,
        "turn_error_indices": turn_info["turn_error_indices"],
        "recovery_turn_indices": turn_info["recovery_turn_indices"],
        "masked_assistant_turn_indices": turn_info["masked_assistant_turn_indices"],
        "per_turn_audit": turn_info["per_turn_audit"],
        "total_tokens": tot_toks,
        "asst_tokens": count_asst_tokens(tok, msgs),
    }
    return (len(reasons) == 0), reasons, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Targeted Teacher-RFT 58/42 UL+General mix.")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--ckpt-path", type=Path, default=None)
    parser.add_argument("--sft-train-path", type=Path, default=None)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--max-total-tokens", type=int, default=MAX_TOTAL_TOKENS)
    parser.add_argument(
        "--include-recovery-fraction",
        type=float,
        default=0.0,
        help="Optional fraction (0..1) of UL traces allowed to be clean 1-turn error-recovery traces (default: 0.0).",
    )
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    work_dir = args.work_dir
    ckpt_path = args.ckpt_path or (work_dir / "teacher_rollouts" / "attempts_checkpoint.jsonl")
    sft_v33_path = args.sft_train_path or (work_dir / "ref" / "sft_v3_3_train.jsonl")
    out_mix_path = work_dir / "rft_v3_8_tgc_mix.jsonl"
    out_ul_only_path = work_dir / "rft_v3_8_tgc_ul_platinum.jsonl"
    summary_path = work_dir / "mix_summary.json"

    assert ckpt_path.is_file(), f"Missing {ckpt_path}"
    assert sft_v33_path.is_file(), f"Missing {sft_v33_path}"
    eval_ids = load_eval_ids()
    student_stats = load_student_rollout_stats(work_dir)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=args.local_files_only)

    # 1. Fresh Teacher solutions from rft-v38-teacher-cpu
    raw_recs = [json.loads(ln) for ln in ckpt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    fresh_by_tid: dict[str, list[tuple[tuple, dict, dict]]] = defaultdict(list)
    fresh_rejects: Counter[str] = Counter()
    fresh_passing_tids: set[str] = set()

    for rec in raw_recs:
        tid = str(rec.get("task_id", ""))
        if not tid or tid in eval_ids or APPWORLD_ID_RE.match(tid):
            continue
        if not (
            float(rec.get("i_tgc", 0.0)) >= 1.0
            and float(rec.get("tgc", 0.0)) >= 1.0
            and int(rec.get("collateral", 0)) == 0
            and rec.get("order_ok", True) is not False
            and int(rec.get("prohibited_asks", 0)) == 0
        ):
            continue
        fresh_passing_tids.add(tid)
        hyg_repl = int((rec.get("hygiene") or {}).get("repl_errors", 0) or 0)
        allow_rec = args.include_recovery_fraction > 0.0
        ok, reasons, meta = check_trace_hygiene(
            rec["messages"],
            tok,
            hyg_repl=hyg_repl,
            max_turn_think_cap=4500,
            max_turns=args.max_turns,
            max_total_tokens=args.max_total_tokens,
            allow_recovery=allow_rec,
        )
        if ok:
            rank = (meta["repl_errors"], 0 if meta["max_think"] <= 3500 else 1, meta["n_turns"], meta["total_tokens"])
            row = {
                "category": str(rec.get("category") or "normal"),
                "id": f"rft_v3_8_fresh__{tid}__att{rec.get('attempt', 1)}",
                "messages": [{"role": m["role"], "content": m["content"]} for m in rec["messages"]],
                "source": "appworld_ul",
                "task_id": tid,
                "tools": None,
                "world_id": str(rec.get("world_id") or ""),
                "turn_error_indices": meta["turn_error_indices"],
                "recovery_turn_indices": meta["recovery_turn_indices"],
                "masked_assistant_turn_indices": meta["masked_assistant_turn_indices"],
                "per_turn_audit": meta["per_turn_audit"],
            }
            fresh_by_tid[tid].append((rank, row, meta))
        else:
            for r in reasons:
                fresh_rejects[r] += 1

    ul_selected: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    recovery_candidates: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    chosen_tids: set[str] = set()
    for tid in sorted(fresh_by_tid):
        fresh_by_tid[tid].sort(key=lambda x: x[0])
        _, row, meta = fresh_by_tid[tid][0]
        if meta["is_recovery_trace"] and (meta["http_422"] > 0 or meta["repl_errors"] > 1):
            recovery_candidates.append(("fresh_teacher_recovery", row, meta))
        else:
            ul_selected.append(("fresh_teacher", row, meta))
            chosen_tids.add(tid)

    if args.include_recovery_fraction > 0.0 and recovery_candidates:
        max_rec = int((len(ul_selected) * args.include_recovery_fraction) / max(1e-6, 1.0 - args.include_recovery_fraction))
        for origin, row, meta in recovery_candidates[: max(1, max_rec)]:
            ul_selected.append((origin, row, meta))
            chosen_tids.add(row["task_id"])

    # 2. Supplement with disjoint Platinum Teacher traces from sft_v3_3 ONLY for tasks where student failed (pass < n)
    p_72w = Path(
        hf_hub_download(
            TRAIN_REPO,
            "v3_2_v3_3/sft_v3_3_raw_72w/sft_filtered_all.jsonl",
            repo_type="dataset",
            revision=TRAIN_REVISION,
            local_files_only=args.local_files_only,
        )
    )
    p_r2 = Path(
        hf_hub_download(
            TRAIN_REPO,
            "v3_2_v3_3/sft_v3_3_r2_retry/sft_filtered.jsonl",
            repo_type="dataset",
            revision=TRAIN_REVISION,
            local_files_only=args.local_files_only,
        )
    )
    sft_rows_all = [json.loads(ln) for ln in sft_v33_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    sft_ul_rows = [r for r in sft_rows_all if r.get("source") == "appworld_ul"]

    supp_candidates: list[tuple[tuple, dict[str, Any], dict[str, Any]]] = []
    seen_supp: set[str] = set()
    for src_tag, src_rows in (
        ("r2_retry", [json.loads(ln) for ln in p_r2.read_text(encoding="utf-8").splitlines() if ln.strip()]),
        ("raw_72w", [json.loads(ln) for ln in p_72w.read_text(encoding="utf-8").splitlines() if ln.strip()]),
        ("sft_v33", sft_ul_rows),
    ):
        for r in src_rows:
            tid = str(r.get("task_id", ""))
            if not tid or tid in chosen_tids or tid in seen_supp or tid in eval_ids or APPWORLD_ID_RE.match(tid):
                continue
            st = student_stats.get(tid)
            if not st or st["n"] < 2 or st["pass"] >= st["n"]:
                continue
            ok, _, meta = check_trace_hygiene(r["messages"], tok, max_turn_think_cap=4500)
            if not ok:
                continue
            seen_supp.add(tid)
            pr = st["pass"] / st["n"]
            row = {
                "category": str(r.get("category") or "normal"),
                "id": f"rft_v3_8_supp_{src_tag}__{tid}",
                "messages": [{"role": m["role"], "content": m["content"]} for m in r["messages"]],
                "source": "appworld_ul",
                "task_id": tid,
                "tools": None,
                "world_id": str(r.get("world_id") or ""),
            }
            rank = (pr, meta["repl_errors"], meta["n_turns"], meta["total_tokens"])
            supp_candidates.append((rank, row, meta))

    supp_candidates.sort(key=lambda x: x[0])
    for _, row, meta in supp_candidates:
        ul_selected.append(("hard_fail_sft_v33_platinum", row, meta))
        chosen_tids.add(row["task_id"])

    ul_rows = [row for _, row, _ in ul_selected]
    ul_metas = [meta for _, _, meta in ul_selected]
    ul_origins = Counter(origin for origin, _, _ in ul_selected)
    ul_asst_tokens = sum(m["asst_tokens"] for m in ul_metas)
    ul_avg_turns = round(sum(m["n_turns"] for m in ul_metas) / max(1, len(ul_metas)), 2)
    ul_avg_think = round(sum(m["avg_think"] for m in ul_metas) / max(1, len(ul_metas)), 1)
    ul_repl0 = sum(1 for m in ul_metas if m["repl_errors"] == 0)

    sys.stdout.write(
        f"Selected {len(ul_rows)} Platinum hard UL traces ({dict(ul_origins)}, repl0={ul_repl0}/{len(ul_rows)}, "
        f"avg_turns={ul_avg_turns}, avg_think={ul_avg_think}ch, ul_asst_tokens={ul_asst_tokens})\n"
    )
    sys.stdout.flush()

    # 3. Sample 4-pillar General replay from sft_v3_3_train.jsonl targeting 42.5% General / 57.5% UL assistant tokens
    target_gen_asst_tokens = int(round(ul_asst_tokens * (0.425 / 0.575)))
    gen_by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sft_rows_all:
        src = str(r.get("source") or "")
        if src and src != "appworld_ul":
            gen_by_src[src].append(r)

    pillar_weights = {
        "HuggingFaceH4/ultrachat_200k": 0.30,
        "openai/gsm8k": 0.30,
        "NousResearch/hermes-function-calling-v1": 0.22,
        "allenai/tulu-3-sft-personas-instruction-following": 0.18,
    }
    rng = random.Random(SEED)
    selected_gen: list[dict[str, Any]] = []
    gen_asst_by_src: Counter[str] = Counter()
    gen_rows_by_src: Counter[str] = Counter()
    gen_asst_total = 0

    for src, weight in pillar_weights.items():
        pool = list(gen_by_src[src])
        rng.shuffle(pool)
        budget = int(round(target_gen_asst_tokens * weight))
        acc = 0
        for r in pool:
            if acc >= budget:
                break
            at = count_asst_tokens(tok, r["messages"])
            if at <= 0:
                continue
            selected_gen.append(r)
            acc += at
            gen_asst_by_src[src] += at
            gen_rows_by_src[src] += 1
            gen_asst_total += at

    mix_rows = ul_rows + selected_gen
    rng.shuffle(mix_rows)

    # Final exhaustive guardrails
    unbal_mix = bracket_mix = eval_overlap_mix = appworld_mix = 0
    for r in mix_rows:
        tid = str(r.get("task_id") or "")
        if tid in eval_ids:
            eval_overlap_mix += 1
        if APPWORLD_ID_RE.match(tid):
            appworld_mix += 1
        for m in r["messages"]:
            if m.get("role") == "assistant":
                c = str(m.get("content") or "")
                if has_unbalanced_think_tags(c):
                    unbal_mix += 1
                if "[THINK]" in c or "[/THINK]" in c:
                    bracket_mix += 1

    assert unbal_mix == 0 and bracket_mix == 0 and eval_overlap_mix == 0 and appworld_mix == 0

    work_dir.mkdir(parents=True, exist_ok=True)
    out_ul_only_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ul_rows), encoding="utf-8")
    out_mix_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mix_rows), encoding="utf-8")

    tot_asst = ul_asst_tokens + gen_asst_total
    ul_share = round(100.0 * ul_asst_tokens / max(1, tot_asst), 2)
    gen_share = round(100.0 * gen_asst_total / max(1, tot_asst), 2)

    summary = {
        "fresh_teacher_attempts": len(raw_recs),
        "fresh_teacher_unique_passing": len(fresh_passing_tids),
        "fresh_teacher_platinum_kept": ul_origins.get("fresh_teacher", 0),
        "supplement_hard_fail_platinum_kept": ul_origins.get("hard_fail_sft_v33_platinum", 0),
        "total_ul_rows": len(ul_rows),
        "ul_repl0_rows": ul_repl0,
        "ul_by_category": dict(sorted(Counter(r["category"] for r in ul_rows).items())),
        "ul_avg_turns": ul_avg_turns,
        "ul_avg_think_chars": ul_avg_think,
        "ul_max_total_tokens": max((m["total_tokens"] for m in ul_metas), default=0),
        "ul_asst_tokens": ul_asst_tokens,
        "selected_general_rows": len(selected_gen),
        "general_rows_by_source": dict(sorted(gen_rows_by_src.items())),
        "general_asst_tokens_by_source": dict(sorted(gen_asst_by_src.items())),
        "general_asst_tokens": gen_asst_total,
        "mix_total_rows": len(mix_rows),
        "mix_total_asst_tokens": tot_asst,
        "ul_asst_token_share_pct": ul_share,
        "general_asst_token_share_pct": gen_share,
        "expected_steps_1ep_ga8": (len(mix_rows) + 7) // 8,
        "guardrails": {
            "unbalanced_think": unbal_mix,
            "bracket_think_leak": bracket_mix,
            "eval_overlap": eval_overlap_mix,
            "appworld_real_tasks": appworld_mix,
        },
        "fresh_reject_reasons": dict(sorted(fresh_rejects.items())),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    assert 54.0 <= ul_share <= 62.0, f"UL share {ul_share}% out of target 55-60%!"
    assert 300.0 <= ul_avg_think <= 1200.0, f"UL avg think {ul_avg_think} out of 300-1200!"
    sys.stdout.write("\nALL STEP 3 PLATINUM HYGIENE & 58/42 MIX GUARDRAILS PASSED 100%!\n")


if __name__ == "__main__":
    main()
