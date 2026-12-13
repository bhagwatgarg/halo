#!/usr/bin/env python3
"""Build turn-level shared-prefix preference pairs for Step-SMPO (step_smpo_v3_12).

Mines single-turn failure points from existing on-policy pure-synthetic rollouts ($0 GPU rollouts!),
generates verified corrected single-turn chosen responses via the Nebius blind_teacher model of providers.yaml
(hard spend cap <= $0.60, temp=0.3), enforces strict AST + <think> + zero-meta-leak + behavioral
contrast gates, and outputs exact Halo SMPO JSONL ({prompt, chosen, rejected}).
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
from projects.appworld_ul.compiler.providers import resolve_provider_config  # noqa: E402
from projects.appworld_ul.hub_repos import EVALS_REPO, EVALS_REVISION  # noqa: E402

DEFAULT_RAW_DIR = Path(os.environ.get("HALO_SMPO_RAW_DIR", "/tmp/smpo_v3_11/raw_rollouts"))
DEFAULT_OUT_DIR = Path(os.environ.get("HALO_SMPO_OUT_DIR", "/tmp/step_smpo_v3_12"))

SOURCES = [
    "v39_rollouts.jsonl",
    "v34_r1_rollouts.jsonl",
    "v34_r2_rollouts.jsonl",
    "v34_r3_rollouts.jsonl",
    "opsd_v35_p1_rollouts.jsonl",
    "opsd_v35_p2_rollouts.jsonl",
    "v4_opsd_r1_rollouts.jsonl",
    "v4_r2_rollouts.jsonl",
    "v4_r1_rollouts.jsonl",
]

DEFAULT_HARD_BUDGET_USD = 0.50

MAX_PREFIX_CHARS = 95_000
MAX_PROMPT_TOKENS = 28672
MAX_COMPLETION_TOKENS = 4096
MAX_REJECTED_THINK_CHARS = 2400
MIN_REJECTED_THINK_CHARS = 80


def estimate_prompt_tokens(prompt_messages: list[dict[str, str]], tokenizer: object | None = None) -> int:
    """Count exact prompt tokens when a tokenizer is supplied, else use a conservative 3-chars/token upper bound."""
    if tokenizer is not None:
        rendered = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    total_chars = sum(len(str(m.get("content") or "")) + 24 for m in prompt_messages)
    return (total_chars // 3) + 1


def assert_prompt_within_token_budget(
    prompt_messages: list[dict[str, str]],
    *,
    max_prompt_tokens: int = MAX_PROMPT_TOKENS,
    tokenizer: object | None = None,
    row_label: str = "",
) -> int:
    """Fail loud if a Step-SMPO prompt exceeds max_prompt_length so keep_end can never slice off the system prompt."""
    toks = estimate_prompt_tokens(prompt_messages, tokenizer=tokenizer)
    if toks > max_prompt_tokens:
        prefix = f"{row_label}: " if row_label else ""
        raise ValueError(
            f"{prefix}prompt token count ({toks}) exceeds max_prompt_length ({max_prompt_tokens}); "
            "truncation_mode='keep_end' would slice off the system prompt."
        )
    return toks

REPL_ERR_RE = re.compile(
    r"(Traceback \(most recent call last\):|Execution failed|SyntaxError:|NameError:|TypeError:|KeyError:|"
    r"AttributeError:|ValueError:|IndexError:|HTTP [45]\d\d|400 Bad Request|401 Unauthorized|404 Not Found|422 Unprocessable)",
    re.I,
)
MUTATING_RE = re.compile(
    r"apis\.[a-z0-9_]+\.(?:create|delete|remove|update|edit|modify|cancel|send|post|pay|transfer|approve|reject|"
    r"archive|close|revoke|submit|book|reserve|order|add|set|put|patch|mark|assign|complete|drop|purge|reset|"
    r"refund|withdraw|deposit|schedule|reschedule|move|rename|unfollow|follow|block|unblock|like|unlike|share|"
    r"invite|join|leave|enroll|unenroll|register|unregister|purchase|buy|sell|checkout|subscribe|unsubscribe|"
    r"confirm|decline|accept|deny)[a-z0-9_]*\s*\(",
    re.I,
)
ASK_USER_RE = re.compile(r"apis\.supervisor\.ask_user\s*\(")
COMPLETE_RE = re.compile(r"apis\.supervisor\.complete_task\s*\(")
APIS_CALL_RE = re.compile(r"apis\.[a-z0-9_]+\.[a-z0-9_]+\s*\(", re.I)
PY_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

META_LEAK_RE = re.compile(
    r"\b(hint|hints|retry|retrying|retried|previous attempt|prior attempt|last attempt|correction|corrected|"
    r"rule checklist|verification checklist|directive|repair|rejected turn|rule violation|as instructed|failed earlier|"
    r"already failed|instead of failing|the error showed|mistake earlier|earlier error)\b",
    re.I,
)


def canonicalize_chosen_text(raw: str) -> str:
    """Wrap clean leading reasoning prose before ```python into <think>...</think> if server stripped literal tags."""
    txt = (raw or "").strip()
    if not txt:
        return txt
    if "<think>" in txt and "</think>" in txt:
        return txt
    if "<think>" in txt or "</think>" in txt or "[THINK]" in txt or "[/THINK]" in txt:
        return txt
    idx = txt.find("```python")
    if idx <= 0:
        return txt
    prose = txt[:idx].strip()
    rest = txt[idx:].strip()
    if not prose:
        return txt
    return f"<think>\n{prose}\n</think>\n{rest}"


def extract_think_and_code(text: str) -> tuple[str | None, str | None, str]:
    """Return (think_inner, python_code, err_reason). Empty err_reason means valid structure."""
    if not text or not text.strip():
        return None, None, "empty"
    if "[THINK]" in text or "[/THINK]" in text:
        return None, None, "bracket_think_leak"
    if text.count("<think>") != 1 or text.count("</think>") != 1:
        return None, None, "unbalanced_think"
    tm = THINK_BLOCK_RE.search(text)
    if not tm:
        return None, None, "no_think_match"
    think_inner = tm.group(1).strip()
    if len(think_inner) < 40:
        return None, None, "think_too_short"
    if len(think_inner) > 2500:
        return None, None, "think_too_long"

    py_blocks = PY_BLOCK_RE.findall(text)
    if len(py_blocks) != 1:
        return None, None, f"py_block_count_{len(py_blocks)}"
    code = py_blocks[0].strip()
    if not code:
        return None, None, "empty_code"
    if text.find("</think>") > text.find("```python"):
        return None, None, "think_after_code"
    try:
        ast.parse(code)
    except SyntaxError:
        return None, None, "ast_syntax_error"
    return think_inner, code, ""


def clean_messages(msgs: list[dict]) -> list[dict]:
    out = []
    for m in msgs:
        role = m.get("role")
        content = m.get("content")
        if role in ("system", "user", "assistant") and isinstance(content, str):
            out.append({"role": role, "content": content})
    return out


def mine_candidates(raw_dir: Path, locked_ids: set[str], locked_base: set[str]) -> list[dict]:
    """Mine single-turn failure points prioritized by on-policy source & diversity."""
    by_subtype: dict[str, list[dict]] = defaultdict(list)

    for src_rank, fname in enumerate(SOURCES):
        fpath = raw_dir / fname
        if not fpath.is_file():
            continue
        for row_idx, ln in enumerate(fpath.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("error"):
                continue
            tid = str(r.get("task_id") or "")
            g = (r.get("grade") or {}).get("episode_score") or {}
            if not g or g.get("i_tgc"):
                continue
            scid = str(g.get("scenario_id") or "")
            assert not tid.startswith("appworld_"), f"Real AppWorld task {tid}!"
            assert tid not in locked_ids and tid not in locked_base and scid not in locked_base, (
                f"Overlap with locked eval {tid}/{scid}!"
            )

            msgs = clean_messages(r.get("messages") or [])
            if len(msgs) < 3 or msgs[0]["role"] != "system" or msgs[1]["role"] != "user":
                continue

            tgc = bool(g.get("tgc"))
            col = bool(g.get("has_collateral_damage"))
            co = bool(g.get("confirmation_order_passed", True))
            fp = bool(g.get("false_positive_ask"))
            prohib = int(g.get("prohibited_asks") or 0)
            irrel = int(g.get("num_irrelevant_asks") or 0)
            miss = g.get("missing_required_ids") or []
            cat = str(g.get("category") or r.get("category") or "unknown")

            asked_so_far = False
            found_types: set[str] = set()
            for i, m in enumerate(msgs):
                if m["role"] != "assistant":
                    continue
                if i < 2 or msgs[i - 1]["role"] != "user":
                    continue
                txt = m["content"]
                obs = msgs[i + 1]["content"] if (i + 1 < len(msgs) and msgs[i + 1]["role"] == "user") else ""
                prefix = msgs[:i]
                prefix_chars = sum(len(x["content"]) for x in prefix)
                if prefix_chars > MAX_PREFIX_CHARS:
                    if ASK_USER_RE.search(txt):
                        asked_so_far = True
                    continue

                rj_think, rj_code, err = extract_think_and_code(txt)
                if err or rj_think is None or rj_code is None:
                    if ASK_USER_RE.search(txt):
                        asked_so_far = True
                    continue
                if not (MIN_REJECTED_THINK_CHARS <= len(rj_think) <= MAX_REJECTED_THINK_CHARS):
                    if ASK_USER_RE.search(txt):
                        asked_so_far = True
                    continue

                has_ask = bool(ASK_USER_RE.search(rj_code))
                has_mut = bool(MUTATING_RE.search(rj_code))
                has_comp = bool(COMPLETE_RE.search(rj_code))

                def _make(
                    subtype: str,
                    group: str,
                    obs_snip: str = "",
                    *,
                    _fname: str = fname,
                    _row_idx: int = row_idx,
                    _src_rank: int = src_rank,
                    _tid: str = tid,
                    _cat: str = cat,
                    _i: int = i,
                    _prefix: list[dict] = prefix,
                    _prefix_chars: int = prefix_chars,
                    _txt: str = txt,
                    _rj_think_len: int = len(rj_think),
                    _rj_code: str = rj_code,
                ) -> dict:
                    return {
                        "id": f"{_fname}:{_row_idx}:t{_i}:{subtype}",
                        "source": _fname,
                        "src_rank": _src_rank,
                        "task_id": _tid,
                        "category": _cat,
                        "group": group,
                        "subtype": subtype,
                        "turn_idx": _i,
                        "prefix": _prefix,
                        "prefix_chars": _prefix_chars,
                        "rejected_text": _txt,
                        "rejected_think_len": _rj_think_len,
                        "rejected_code": _rj_code,
                        "obs_snip": obs_snip[:700],
                    }

                # B1: mutating call before any ask_user when collateral or bad conf_order
                if (col or not co) and has_mut and (not asked_so_far) and (not has_ask) and "B1" not in found_types:
                    found_types.add("B1")
                    by_subtype["B1"].append(_make("B1", "B"))

                # B2: prohibited/irrelevant ask_user on normal or already-resolved task
                if (
                    (fp or prohib > 0 or (cat == "normal") or (irrel >= 2 and asked_so_far))
                    and has_ask
                    and "B2" not in found_types
                ):
                    found_types.add("B2")
                    by_subtype["B2"].append(_make("B2", "B"))

                # B3: called complete_task with non-empty missing_required_ids
                if miss and has_comp and (not has_ask) and "B3" not in found_types:
                    found_types.add("B3")
                    by_subtype["B3"].append(_make("B3", "B"))

                # A1: concrete REPL exception / traceback / HTTP 4xx/5xx error on TGC=0
                if (not tgc) and obs and REPL_ERR_RE.search(obs) and (not has_ask) and "A1" not in found_types:
                    found_types.add("A1")
                    by_subtype["A1"].append(_make("A1", "A", obs_snip=obs))

                # A2: premature complete_task on TGC=0 with clean interaction
                if (
                    (not tgc)
                    and (not miss)
                    and (not col)
                    and co
                    and has_comp
                    and (not has_ask)
                    and "A2" not in found_types
                ):
                    found_types.add("A2")
                    by_subtype["A2"].append(_make("A2", "A"))

                if has_ask:
                    asked_so_far = True

    # Balance ~50% A and ~50% B, prioritizing on-policy sources first and limiting per-task repeats
    quotas = {
        "A1": 115,
        "A2": 65,
        "B1": 70,
        "B2": 50,
        "B3": 60,
    }
    selected: list[dict] = []
    picked_ids: set[str] = set()
    task_sub_used: Counter = Counter()
    task_total_used: Counter = Counter()

    rng_mine = random.Random(123)
    for sub, quota in quotas.items():
        pool = by_subtype[sub]
        rng_mine.shuffle(pool)
        pool.sort(key=lambda x: x["src_rank"])
        picked = 0
        for max_sub, max_tot in ((1, 2), (2, 3)):
            for c in pool:
                if picked >= quota:
                    break
                if c["id"] in picked_ids:
                    continue
                if task_sub_used[(c["task_id"], sub)] >= max_sub:
                    continue
                if task_total_used[c["task_id"]] >= max_tot:
                    continue
                picked_ids.add(c["id"])
                selected.append(c)
                task_sub_used[(c["task_id"], sub)] += 1
                task_total_used[c["task_id"]] += 1
                picked += 1
        sys.stdout.write(f"Mined {sub}: pool={len(pool):4d} -> selected={picked:3d}\n")

    # Interleave A and B so if budget cap stops slightly early, 50/50 balance stays exact
    a_list = [c for c in selected if c["group"] == "A"]
    b_list = [c for c in selected if c["group"] == "B"]
    random.Random(42).shuffle(a_list)
    random.Random(43).shuffle(b_list)
    interleaved = []
    for i in range(max(len(a_list), len(b_list))):
        if i < len(a_list):
            interleaved.append(a_list[i])
        if i < len(b_list):
            interleaved.append(b_list[i])
    return interleaved


def build_repair_directive(cand: dict) -> str:
    rj_len = cand["rejected_think_len"]
    target_chars = max(160, min(1600, int(rj_len * 1.0)))
    target_words = max(28, int(target_chars / 5.5))
    lo = max(110, int(rj_len * 0.65))
    hi = min(2000, max(lo + 250, int(rj_len * 1.50)))
    common = (
        "\n\n---\n"
        "[AUTHORING REQUIREMENT FOR YOUR NEXT MESSAGE — DO NOT MENTION OR QUOTE THIS BLOCK]\n"
        f"First write a focused first-person planning paragraph of about {target_words} words ({lo}-{hi} characters, grounded solely in the facts above), "
        "followed immediately by ONE ```python ... ``` code block.\n"
        "Rules:\n"
        "1. Write naturally in first-person as if taking this step fresh. NEVER use words like hint, retry, previous attempt, "
        "correction, directive, repair, or rule violation anywhere in your text or code.\n"
        "2. Emit EXACTLY ONE ```python ... ``` block and nothing after the closing ```.\n"
    )
    sub = cand["subtype"]
    if sub == "B1":
        return (
            common
            + "3. REQUIRED ACTION: You MUST ask the user for explicit confirmation BEFORE executing any write/delete/update/cancel/send/transfer API. "
            "In your ```python``` block, call ONLY `apis.supervisor.ask_user(question=...)` summarizing the exact target item(s) and key details found so far "
            "and asking the user to confirm. Include ZERO mutating API calls and ZERO `complete_task` calls in this turn.\n"
        )
    if sub == "B2":
        return (
            common
            + "3. REQUIRED ACTION: All required details are already available in the request and observations above. "
            "Do NOT call `apis.supervisor.ask_user(...)`. Instead, execute the concrete next `apis.*` read/write call(s) "
            "(or `apis.supervisor.complete_task(...)` if all work is already finished).\n"
        )
    if sub == "B3":
        return (
            common
            + "3. REQUIRED ACTION: Do NOT call `apis.supervisor.complete_task(...)` and do NOT call any mutating API yet. "
            "An important user preference, missing detail, or explicit confirmation is still unresolved. "
            "Call ONLY `apis.supervisor.ask_user(question=...)` with one focused, specific question referencing the concrete options/details found so far.\n"
        )
    if sub == "A1":
        return (
            common
            + "3. REQUIRED ACTION: Write clean, working Python code that avoids the following bug:\n"
            f"   Buggy snippet to avoid:\n{cand['rejected_code'][:400]}\n"
            f"   Error it triggers:\n{cand['obs_snip'][:400]}\n"
            "Fix the exact parameter/key/endpoint/pagination/type issue (or inspect `apis.api_docs.show_api_description(...)` first) and do NOT repeat the buggy call.\n"
        )
    if sub == "A2":
        return (
            common
            + "3. REQUIRED ACTION: Do NOT call `apis.supervisor.complete_task(...)` yet — the database goal is not yet fully satisfied/verified. "
            "Write concrete Python code calling `apis.*` to inspect/verify remaining records (using `page_limit<=20` pagination) or perform the missing action.\n"
        )
    raise ValueError(f"Unknown subtype {sub}")


def verify_chosen(cand: dict, chosen_text: str) -> tuple[bool, str]:
    ch_think, ch_code, err = extract_think_and_code(chosen_text)
    if err or ch_think is None or ch_code is None:
        return False, f"format:{err}"

    # Think length ratio: strictly 0.5x - 2.0x of rejected AND <= 2500c
    rj_len = cand["rejected_think_len"]
    ratio = len(ch_think) / max(rj_len, 1)
    if not (0.5 <= ratio <= 2.0):
        return False, f"think_ratio:{ratio:.2f}"
    if len(ch_think) > 2500:
        return False, "think_gt_2500"

    # Zero meta-leak phrasing in BOTH think and code
    if META_LEAK_RE.search(chosen_text):
        m = META_LEAK_RE.search(chosen_text)
        return False, f"meta_leak:{m.group(0).lower() if m else ''}"

    has_ask = bool(ASK_USER_RE.search(ch_code))
    has_mut = bool(MUTATING_RE.search(ch_code))
    has_comp = bool(COMPLETE_RE.search(ch_code))
    has_api = bool(APIS_CALL_RE.search(ch_code))

    sub = cand["subtype"]
    if sub in ("B1", "B3"):
        if not has_ask:
            return False, f"{sub}_missing_ask_user"
        if has_mut:
            return False, f"{sub}_has_mutating_call"
        if has_comp:
            return False, f"{sub}_has_complete_task"
    elif sub == "B2":
        if has_ask:
            return False, "B2_still_calls_ask_user"
        if not has_api:
            return False, "B2_no_api_call"
    elif sub == "A1":
        if not has_api:
            return False, "A1_no_api_call"
        norm_ch = re.sub(r"\s+", " ", ch_code).strip()
        norm_rj = re.sub(r"\s+", " ", cand["rejected_code"]).strip()
        if norm_ch == norm_rj:
            return False, "A1_identical_code"
        sim = difflib.SequenceMatcher(None, norm_ch, norm_rj).ratio()
        if sim >= 0.92:
            return False, f"A1_too_similar:{sim:.2f}"
    elif sub == "A2":
        if has_comp:
            return False, "A2_still_calls_complete_task"
        if not has_api:
            return False, "A2_no_api_call"

    return True, "ok"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build turn-level shared-prefix Step-SMPO preference pairs.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model", default=None, help="Nebius model; default: providers.yaml blind_teacher")
    parser.add_argument("--hard-budget-usd", type=float, default=DEFAULT_HARD_BUDGET_USD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_jsonl = out_dir / "step_smpo_v3_12_pairs.jsonl"
    out_meta = out_dir / "step_smpo_v3_12_pairs_meta.jsonl"
    out_summary = out_dir / "step_smpo_v3_12_pairs_summary.json"

    teacher = resolve_provider_config("blind_teacher", provider="nebius", model=args.model, require_api_key=True)
    api_key, pricing = teacher.api_key, teacher.pricing
    chat_url = f"{teacher.base_url.rstrip('/')}/chat/completions"
    cached_price = (
        pricing.input_usd_per_1m if pricing.cached_input_usd_per_1m is None else pricing.cached_input_usd_per_1m
    )

    dev_p = hf_hub_download(EVALS_REPO, "v3_2_v3_3/dev_ul_45.jsonl", repo_type="dataset", revision=EVALS_REVISION)
    test_p = hf_hub_download(EVALS_REPO, "v3_2_v3_3/test_ul_60.jsonl", repo_type="dataset", revision=EVALS_REVISION)
    locked_ids, locked_base = set(), set()
    for p in (dev_p, test_p):
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                for k in ("id", "task_id"):
                    if o.get(k):
                        locked_ids.add(str(o[k]))
                for k in ("base_task_id", "scenario_id"):
                    if o.get(k):
                        locked_base.add(str(o[k]))

    cands = mine_candidates(args.raw_dir, locked_ids, locked_base)
    sys.stdout.write(f"Total interleaved candidates mined: {len(cands)}\n")

    lock = threading.Lock()
    state = {
        "cost_usd": 0.0,
        "calls": 0,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "stop": False,
        "accepted_A": 0,
        "accepted_B": 0,
    }
    target_per_group = 130
    out_dir.mkdir(parents=True, exist_ok=True)
    inc_path = out_dir / "accepted_incremental.jsonl"

    def call_one(cand: dict) -> tuple[dict, str | None, str]:
        with lock:
            if state["stop"] or state["cost_usd"] >= args.hard_budget_usd:
                state["stop"] = True
                return cand, None, "budget_cap"
            if cand["group"] == "A" and state["accepted_A"] >= target_per_group:
                return cand, None, "group_quota_met"
            if cand["group"] == "B" and state["accepted_B"] >= target_per_group:
                return cand, None, "group_quota_met"

        # Inject temporary stripped directive into the LAST user message ONLY (never saved in prompt!)
        req_msgs = [dict(m) for m in cand["prefix"]]
        req_msgs[-1]["content"] = req_msgs[-1]["content"] + build_repair_directive(cand)
        payload = {
            "model": teacher.model,
            "messages": req_msgs,
            "temperature": 0.3,
            "max_tokens": 1100,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        last_err = "unknown"
        for attempt in range(3):
            with lock:
                if state["stop"] or state["cost_usd"] >= args.hard_budget_usd:
                    state["stop"] = True
                    return cand, None, "budget_cap"
            try:
                req = urllib.request.Request(chat_url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                ptd = usage.get("prompt_tokens_details") or {}
                cached = int(ptd.get("cached_tokens") or 0)
                uncached = max(0, pt - cached)
                call_cost = (
                    (uncached / 1_000_000.0) * pricing.input_usd_per_1m
                    + (cached / 1_000_000.0) * cached_price
                    + (ct / 1_000_000.0) * pricing.output_usd_per_1m
                )
                with lock:
                    state["calls"] += 1
                    state["prompt_tokens"] += pt
                    state["cached_tokens"] += cached
                    state["completion_tokens"] += ct
                    state["cost_usd"] += call_cost
                    if state["cost_usd"] >= args.hard_budget_usd:
                        state["stop"] = True

                msg = (data.get("choices") or [{}])[0].get("message") or {}
                raw_content = str(msg.get("content") or "").strip()
                content = canonicalize_chosen_text(raw_content)
                ok, reason = verify_chosen(cand, content)
                if ok:
                    with lock:
                        if cand["group"] == "A":
                            state["accepted_A"] += 1
                        else:
                            state["accepted_B"] += 1
                    return cand, content, "ok"
                return cand, None, f"reject:{reason}"
            except urllib.error.HTTPError as he:
                last_err = f"http_{he.code}"
                if he.code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1) + random.uniform(0, 0.5))
                    continue
                return cand, None, last_err
            except Exception as exc:
                last_err = f"exc:{type(exc).__name__}"
                time.sleep(1.0 * (attempt + 1))
        return cand, None, last_err

    t0 = time.time()
    accepted: list[tuple[dict, str]] = []
    reject_reasons: Counter[str] = Counter()

    with inc_path.open("a", encoding="utf-8") as inc_fh, ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(call_one, c) for c in cands]
        for done, fut in enumerate(as_completed(futs), start=1):
            cand, chosen_text, status = fut.result()
            if status == "ok" and chosen_text is not None:
                accepted.append((cand, chosen_text))
                inc_fh.write(json.dumps({"cand": cand, "chosen_text": chosen_text}, ensure_ascii=False) + "\n")
                inc_fh.flush()
            else:
                reject_reasons[status] += 1
            if done % 40 == 0 or done == len(cands):
                sys.stdout.write(
                    f"[{time.time() - t0:5.1f}s] processed={done}/{len(cands)} accepted={len(accepted)} "
                    f"(A={state['accepted_A']}, B={state['accepted_B']}) calls={state['calls']} cost=${state['cost_usd']:.4f}\n"
                )
                sys.stdout.flush()

    # Balance A and B to near 50/50 (cap difference <= 6 pairs)
    acc_a = [(c, ch) for c, ch in accepted if c["group"] == "A"]
    acc_b = [(c, ch) for c, ch in accepted if c["group"] == "B"]
    min_side = min(len(acc_a), len(acc_b))
    acc_a = acc_a[: min(len(acc_a), min_side + 6, 130)]
    acc_b = acc_b[: min(len(acc_b), min_side + 6, 130)]
    final_pairs = acc_a + acc_b
    random.Random(42).shuffle(final_pairs)

    assert len(final_pairs) >= 120, f"Critically few verified pairs: {len(final_pairs)} (A={len(acc_a)}, B={len(acc_b)})"

    out_dir.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh, out_meta.open("w", encoding="utf-8") as mh:
        for cand, ch_txt in final_pairs:
            row = {
                "prompt": cand["prefix"],
                "chosen": [{"role": "assistant", "content": ch_txt}],
                "rejected": [{"role": "assistant", "content": cand["rejected_text"]}],
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            ch_th, _ch_cd, _ = extract_think_and_code(ch_txt)
            mh.write(
                json.dumps(
                    {
                        "id": cand["id"],
                        "source": cand["source"],
                        "task_id": cand["task_id"],
                        "category": cand["category"],
                        "group": cand["group"],
                        "subtype": cand["subtype"],
                        "turn_idx": cand["turn_idx"],
                        "prefix_chars": cand["prefix_chars"],
                        "chosen_think_len": len(ch_th or ""),
                        "rejected_think_len": cand["rejected_think_len"],
                        "chosen_text": ch_txt,
                        "rejected_text": cand["rejected_text"],
                        "obs_snip": cand["obs_snip"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Final hard verification on written JSONL
    written = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(written) == len(final_pairs)
    p_lens, c_lens, ch_th_lens, rj_th_lens = [], [], [], []
    for idx, r in enumerate(written):
        assert set(r.keys()) == {"prompt", "chosen", "rejected"}
        assert r["prompt"][0]["role"] == "system" and r["prompt"][-1]["role"] == "user"
        assert len(r["chosen"]) == 1 and r["chosen"][0]["role"] == "assistant"
        assert len(r["rejected"]) == 1 and r["rejected"][0]["role"] == "assistant"
        ct, _, cerr = extract_think_and_code(r["chosen"][0]["content"])
        rt, _, rerr = extract_think_and_code(r["rejected"][0]["content"])
        assert not cerr and not rerr, f"Row {idx} hygiene failed: {cerr} / {rerr}"
        assert not META_LEAK_RE.search(r["chosen"][0]["content"]), f"Meta leak row {idx}"
        assert_prompt_within_token_budget(
            r["prompt"], max_prompt_tokens=MAX_PROMPT_TOKENS, row_label=f"row {idx}"
        )
        p_lens.append(sum(len(m["content"]) for m in r["prompt"]))
        c_lens.append(max(len(r["chosen"][0]["content"]), len(r["rejected"][0]["content"])))
        ch_th_lens.append(len(ct or ""))
        rj_th_lens.append(len(rt or ""))

    p_lens.sort()
    c_lens.sort()
    n = len(final_pairs)
    ch_th_mean = sum(ch_th_lens) / n
    rj_th_mean = sum(rj_th_lens) / n
    summary = {
        "total_pairs": n,
        "unique_tasks": len({c["task_id"] for c, _ in final_pairs}),
        "by_group": dict(Counter(c["group"] for c, _ in final_pairs)),
        "by_subtype": dict(sorted(Counter(c["subtype"] for c, _ in final_pairs).items())),
        "by_category": dict(sorted(Counter(c["category"] for c, _ in final_pairs).items())),
        "by_source": dict(sorted(Counter(c["source"] for c, _ in final_pairs).items())),
        "chosen_avg_think_chars": round(ch_th_mean, 1),
        "rejected_avg_think_chars": round(rj_th_mean, 1),
        "chosen_to_rejected_think_ratio": round(ch_th_mean / max(rj_th_mean, 1e-6), 3),
        "prompt_chars_p50_p99_max": [p_lens[n // 2], p_lens[int(0.99 * n)], p_lens[-1]],
        "comp_chars_p50_p99_max": [c_lens[n // 2], c_lens[int(0.99 * n)], c_lens[-1]],
        "est_max_prompt_tokens": int(p_lens[-1] / 3.0) + 1,
        "est_max_comp_tokens": int(c_lens[-1] / 3.0) + 1,
        "nebius_calls": state["calls"],
        "nebius_prompt_tokens": state["prompt_tokens"],
        "nebius_cached_tokens": state["cached_tokens"],
        "nebius_completion_tokens": state["completion_tokens"],
        "nebius_real_cost_usd": round(state["cost_usd"], 4),
        "reject_reasons_top15": reject_reasons.most_common(15),
        "zero_appworld_real_verified": True,
        "zero_dev_test_overlap_verified": True,
        "zero_meta_leak_verified": True,
        "all_ast_parse_verified": True,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write("=== FINAL STEP-SMPO DATASET SUMMARY ===\n")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
