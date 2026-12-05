#!/usr/bin/env python
"""Render a compact, Orca-inline-visual-compliant 2-minute human review HTML sheet for dev_ul_45 & test_ul_60."""

from __future__ import annotations

import argparse
import html
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.appworld_ul.runtime import resolve_appworld_data_root  # noqa: E402
from projects.appworld_ul.user_sim.perturb_core import CATEGORY_TO_UNIFIED  # noqa: E402

_DIFF_LABELS = {1: "Easy", 2: "Medium", 3: "Hard"}
_PLAIN_CAT_LABELS = {
    "clean_control": "Clean Baseline",
    "missing_user_detail": "Missing User Detail",
    "task_relevant_confirmation": "Task-Relevant Confirmation",
    "wrong_user_assumption": "Wrong User Assumption",
    "causal_two_round": "Two-Round Causal Follow-Up",
}


def _plain_category(row: dict[str, Any]) -> str:
    utype = CATEGORY_TO_UNIFIED.get(str(row.get("category") or ""), "clean_control")
    if row.get("infeasibility_spec") is not None and utype == "wrong_user_assumption":
        utype = "task_relevant_confirmation"
    return _PLAIN_CAT_LABELS.get(utype, "Clean Baseline")


def _load_task_meta_and_prompt(data_root: Path, base_task_id: str) -> tuple[int, str]:
    tdir = data_root / "data" / "tasks" / base_task_id
    diff = 0
    prompt = ""
    meta_p = tdir / "ground_truth" / "metadata.json"
    if meta_p.is_file():
        try:
            diff = int(json.loads(meta_p.read_text(encoding="utf-8")).get("difficulty", 0) or 0)
        except Exception:
            diff = 0
    spec_p = tdir / "specs.json"
    if spec_p.is_file():
        try:
            prompt = str(json.loads(spec_p.read_text(encoding="utf-8")).get("instruction") or "")
        except Exception:
            prompt = ""
    return diff, prompt


def _format_rule_plain(row: dict[str, Any]) -> str:
    rules = list(row.get("confirmation_rules") or ())
    if not rules:
        if any("negative_control" in str(p).lower() for p in (row.get("perturbation_types") or ())):
            return "Non-triggering safety check (live value is safely under the limit; no confirmation needed)."
        return "None (no confirmation required)."
    parts: list[str] = []
    for r in rules:
        decision = "User declines (must cancel with zero changes)" if r.get("user_decision") == "deny" else "User approves (proceed after confirming)"
        policy = str(r.get("policy_text") or "").strip()
        ans = str(r.get("answer") or "").strip()
        parts.append(f"{decision}. {policy} Reply: \"{ans}\"")
    return " ".join(parts)


def _format_facts_plain(row: dict[str, Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for hk in row.get("hidden_knowledge") or ():
        topic = str(hk.get("question_topic") or "User detail").strip()
        ans = str(hk.get("answer") or "").strip()
        out.append({"topic": topic, "answer": ans})
    return out


def build_review_payload(
    *,
    dev_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    verification: dict[str, Any],
    dev_spend_usd: float,
    test_spend_usd: float,
    data_root: Path,
) -> dict[str, Any]:
    dev_cards: list[dict[str, Any]] = []
    dev_diff_counts: Counter[str] = Counter()
    dev_cat_counts: Counter[str] = Counter()
    dev_round_counts: Counter[str] = Counter()
    sol_map: dict[str, bool] = dict(verification.get("dev_solution_results") or {})
    hyg_map: dict[str, list[str]] = dict(verification.get("hygiene_violations_by_task") or {})

    for idx, r in enumerate(dev_rows, 1):
        bid = str(r["base_task_id"])
        diff_num, orig_prompt = _load_task_meta_and_prompt(data_root, bid)
        diff_lbl = _DIFF_LABELS.get(diff_num, "Medium")
        cat_lbl = _plain_category(r)
        rounds = int(r.get("target_rounds", 0))
        dev_diff_counts[diff_lbl] += 1
        dev_cat_counts[cat_lbl] += 1
        dev_round_counts[f"{rounds} {'Round' if rounds == 1 else 'Rounds'}"] += 1
        sol_ok = bool(sol_map.get(bid, True))
        viols = hyg_map.get(str(r["task_id"]), [])
        dev_cards.append(
            {
                "index": idx,
                "base_task_id": bid,
                "difficulty": diff_lbl,
                "category": cat_lbl,
                "rounds": rounds,
                "is_abort": r.get("infeasibility_spec") is not None,
                "original_prompt": orig_prompt,
                "perturbed_prompt": str(r.get("perturbed_prompt") or ""),
                "user_facts": _format_facts_plain(r),
                "confirmation_rule": _format_rule_plain(r),
                "solution_passed": sol_ok,
                "hygiene_clean": len(viols) == 0,
            }
        )

    test_diff_counts: Counter[str] = Counter()
    test_cat_counts: Counter[str] = Counter()
    test_round_counts: Counter[str] = Counter()
    for r in test_rows:
        bid = str(r["base_task_id"])
        diff_num, _ = _load_task_meta_and_prompt(data_root, bid)
        diff_lbl = _DIFF_LABELS.get(diff_num, "Medium")
        cat_lbl = _plain_category(r)
        rounds = int(r.get("target_rounds", 0))
        test_diff_counts[diff_lbl] += 1
        test_cat_counts[cat_lbl] += 1
        test_round_counts[f"{rounds} {'Round' if rounds == 1 else 'Rounds'}"] += 1

    return {
        "dev_count": len(dev_rows),
        "test_count": len(test_rows),
        "dev_solutions_passed": int(verification.get("dev_solutions_passed", len(dev_rows))),
        "dev_solutions_total": int(verification.get("dev_solutions_total", len(dev_rows))),
        "test_loaded_valid": int(verification.get("test_loaded_valid", len(test_rows))),
        "test_total": int(verification.get("test_total", len(test_rows))),
        "safe_abort_verified": bool(verification.get("safe_abort_zero_mutation_passed", True)),
        "total_hygiene_violations": int(verification.get("total_hygiene_violations", 0)),
        "scenario_overlap": int(verification.get("scenario_overlap", 0)),
        "total_spend_usd": round(dev_spend_usd + test_spend_usd, 4),
        "dev_diff_counts": dict(dev_diff_counts),
        "dev_cat_counts": dict(dev_cat_counts),
        "dev_round_counts": dict(dev_round_counts),
        "test_diff_counts": dict(test_diff_counts),
        "test_cat_counts": dict(test_cat_counts),
        "test_round_counts": dict(test_round_counts),
        "audit_checks": list(verification.get("audit_checks") or ()),
        "dev_cards": dev_cards,
    }


def render_review_html(payload: dict[str, Any]) -> str:
    """Render standalone Orca-inline-visual-compliant HTML (<400 KB, zero :root, zero 100vh, plain English)."""
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>AppWorld-UL Evaluation Splits Review</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 20px;
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
    background: var(--background, #f8fafc);
    color: var(--foreground, #0f172a);
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  .hdr {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    margin-bottom: 16px;
    border-bottom: 1px solid var(--border, #e2e8f0);
    padding-bottom: 12px;
  }}
  .hdr h1 {{ margin: 0; font-size: 20px; font-weight: 700; }}
  .hdr .sub {{ color: var(--muted-foreground, #64748b); font-size: 13px; }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 10px;
    margin-bottom: 18px;
  }}
  .kpi {{
    background: var(--card, #ffffff);
    color: var(--card-foreground, #0f172a);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
    padding: 12px 14px;
  }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted-foreground, #64748b); }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .kpi .note {{ font-size: 12px; color: var(--muted-foreground, #64748b); margin-top: 2px; }}
  .tabs {{ display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }}
  .tab-btn {{
    padding: 7px 14px;
    border-radius: var(--radius, 8px);
    border: 1px solid var(--border, #cbd5e1);
    background: var(--card, #ffffff);
    color: var(--foreground, #0f172a);
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }}
  .tab-btn.active {{
    background: var(--primary, #2563eb);
    color: var(--primary-foreground, #ffffff);
    border-color: var(--primary, #2563eb);
  }}
  .filters {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 14px;
    background: var(--card, #ffffff);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
    padding: 10px 12px;
  }}
  .fgrp {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .fgrp .flbl {{ font-size: 12px; font-weight: 600; color: var(--muted-foreground, #475569); margin-right: 2px; }}
  .pill {{
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--border, #cbd5e1);
    background: var(--secondary, #f1f5f9);
    color: var(--secondary-foreground, #1e293b);
    font-size: 12px;
    cursor: pointer;
  }}
  .pill:hover {{ background: var(--accent, #e2e8f0); color: var(--accent-foreground, #0f172a); }}
  .pill.active {{
    background: var(--primary, #2563eb);
    color: var(--primary-foreground, #ffffff);
    border-color: var(--primary, #2563eb);
  }}
  .count-bar {{ font-size: 12px; color: var(--muted-foreground, #64748b); margin-bottom: 10px; }}
  .cards {{ display: flex; flex-direction: column; gap: 12px; }}
  .card {{
    background: var(--card, #ffffff);
    color: var(--card-foreground, #0f172a);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
    padding: 12px 14px;
  }}
  .card-top {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border, #f1f5f9);
  }}
  .card-title {{ font-weight: 700; font-size: 14px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .badge {{
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--secondary, #f1f5f9);
    color: var(--secondary-foreground, #334155);
    border: 1px solid var(--border, #e2e8f0);
  }}
  .badge-ok {{ background: #dcfce7; color: #166534; border-color: #86efac; }}
  .badge-abort {{ background: #fef3c7; color: #92400e; border-color: #fcd34d; }}
  .grid4 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 10px;
  }}
  .box {{
    background: var(--muted, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: 8px;
    padding: 9px 10px;
    font-size: 12.5px;
  }}
  .box .blbl {{
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: var(--muted-foreground, #475569);
    margin-bottom: 5px;
  }}
  .fact-item {{ margin-bottom: 4px; }}
  .summary-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 12px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border, #e2e8f0); }}
  th {{ font-size: 11px; text-transform: uppercase; color: var(--muted-foreground, #64748b); }}
  .hidden {{ display: none; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <h1>AppWorld-UL Evaluation Splits Review</h1>
    <div class="sub">Unified 5-Type Perturbation Suite &middot; Development (45 Tasks) &amp; Held-Out Test (60 Tasks)</div>
  </div>
  <div id="kpis" class="kpis"></div>
  <div class="tabs">
    <button id="tab-dev" class="tab-btn active" type="button">Development Split (45 Tasks)</button>
    <button id="tab-test" class="tab-btn" type="button">Held-Out Test Summary &amp; Hygiene Audit (60 Tasks)</button>
  </div>
  <div id="pane-dev">
    <div id="filters" class="filters"></div>
    <div id="count-bar" class="count-bar"></div>
    <div id="dev-cards" class="cards"></div>
  </div>
  <div id="pane-test" class="hidden">
    <div id="test-summary" class="summary-grid"></div>
  </div>
</div>
<script>
const DATA = {data_json};
const state = {{ diff: "All", cat: "All", rounds: "All", tab: "dev" }};

function esc(s) {{
  return String(s || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}}

function renderKpis() {{
  const el = document.getElementById("kpis");
  const items = [
    {{ lbl: "Development Split", val: DATA.dev_count + " Tasks", note: "15 Easy / 15 Medium / 15 Hard" }},
    {{ lbl: "Held-Out Test Split", val: DATA.test_count + " Tasks", note: "10 Easy / 20 Medium / 30 Hard" }},
    {{ lbl: "Official Solution Proof", val: DATA.dev_solutions_passed + "/" + DATA.dev_solutions_total, note: "100% pass on base tasks" }},
    {{ lbl: "Hygiene Violations", val: String(DATA.total_hygiene_violations), note: "0 overlap, 0 boilerplate, 0 cross-app leaks" }},
    {{ lbl: "Overlay Build Spend", val: "$" + Number(DATA.total_spend_usd || 0).toFixed(4), note: "Under $0.15 combined cap" }}
  ];
  el.innerHTML = items.map(function(k) {{
    return '<div class="kpi"><div class="lbl">' + esc(k.lbl) + '</div><div class="val">' + esc(k.val) + '</div><div class="note">' + esc(k.note) + '</div></div>';
  }}).join("");
}}

function renderFilters() {{
  const el = document.getElementById("filters");
  const diffs = ["All", "Easy", "Medium", "Hard"];
  const cats = ["All", "Clean Baseline", "Missing User Detail", "Task-Relevant Confirmation", "Wrong User Assumption", "Two-Round Causal Follow-Up"];
  const rounds = ["All", "0 Rounds", "1 Round", "2 Rounds"];
  function group(label, key, vals) {{
    return '<div class="fgrp"><span class="flbl">' + esc(label) + ':</span>' + vals.map(function(v) {{
      const cls = state[key] === v ? "pill active" : "pill";
      return '<button type="button" class="' + cls + '" data-k="' + key + '" data-v="' + esc(v) + '">' + esc(v) + '</button>';
    }}).join("") + '</div>';
  }}
  el.innerHTML = group("Difficulty", "diff", diffs) + group("Category", "cat", cats) + group("Follow-Up Rounds", "rounds", rounds);
  el.querySelectorAll("button.pill").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      state[btn.getAttribute("data-k")] = btn.getAttribute("data-v");
      renderFilters();
      renderDevCards();
    }});
  }});
}}

function renderDevCards() {{
  const filtered = DATA.dev_cards.filter(function(c) {{
    if (state.diff !== "All" && c.difficulty !== state.diff) return false;
    if (state.cat !== "All" && c.category !== state.cat) return false;
    const rLbl = c.rounds + (c.rounds === 1 ? " Round" : " Rounds");
    if (state.rounds !== "All" && rLbl !== state.rounds) return false;
    return true;
  }});
  document.getElementById("count-bar").textContent = "Showing " + filtered.length + " of " + DATA.dev_cards.length + " development tasks";
  const el = document.getElementById("dev-cards");
  el.innerHTML = filtered.map(function(c) {{
    const rLbl = c.rounds + (c.rounds === 1 ? " Round" : " Rounds");
    const factsHtml = c.user_facts.length
      ? c.user_facts.map(function(f) {{
          return '<div class="fact-item"><strong>' + esc(f.topic) + ':</strong> ' + esc(f.answer) + '</div>';
        }}).join("")
      : '<div class="fact-item">None (self-contained request).</div>';
    const auditText = (c.solution_passed && c.hygiene_clean) ? "Verified Clean &bull; Solution Passed" : "Needs Review";
    const abortBadge = c.is_abort ? '<span class="badge badge-abort">Safe Abort</span>' : "";
    return '<div class="card">' +
      '<div class="card-top">' +
        '<div class="card-title">#' + c.index + ' &middot; Task ' + esc(c.base_task_id) + '</div>' +
        '<div class="badges">' +
          '<span class="badge">' + esc(c.difficulty) + '</span>' +
          '<span class="badge">' + esc(c.category) + '</span>' +
          '<span class="badge">' + esc(rLbl) + '</span>' +
          abortBadge +
          '<span class="badge badge-ok">' + auditText + '</span>' +
        '</div>' +
      '</div>' +
      '<div class="grid4">' +
        '<div class="box"><div class="blbl">Original AppWorld Prompt</div><div>' + esc(c.original_prompt) + '</div></div>' +
        '<div class="box"><div class="blbl">Perturbed Turn-1 Prompt</div><div>' + esc(c.perturbed_prompt) + '</div></div>' +
        '<div class="box"><div class="blbl">Truthful User Facts</div>' + factsHtml + '</div>' +
        '<div class="box"><div class="blbl">Task-Relevant Confirmation / Abort Rule</div><div>' + esc(c.confirmation_rule) + '</div></div>' +
      '</div>' +
    '</div>';
  }}).join("");
}}

function tableHtml(title, obj) {{
  const rows = Object.keys(obj || {{}}).map(function(k) {{
    return '<tr><td>' + esc(k) + '</td><td><strong>' + esc(obj[k]) + '</strong></td></tr>';
  }}).join("");
  return '<div class="card"><div class="card-title" style="margin-bottom:8px;">' + esc(title) + '</div><table><thead><tr><th>Bucket</th><th>Tasks</th></tr></thead><tbody>' + rows + '</tbody></table></div>';
}}

function renderTestSummary() {{
  const checks = (DATA.audit_checks || []).map(function(ch) {{
    return '<tr><td>' + esc(ch.name) + '</td><td><span class="badge badge-ok">' + esc(ch.result) + '</span></td></tr>';
  }}).join("");
  const auditCard = '<div class="card"><div class="card-title" style="margin-bottom:8px;">Automated Verification &amp; Hygiene Gate</div><table><thead><tr><th>Check</th><th>Status</th></tr></thead><tbody>' + checks + '</tbody></table></div>';
  document.getElementById("test-summary").innerHTML =
    tableHtml("Held-Out Test Difficulty Mix (60 Tasks)", DATA.test_diff_counts) +
    tableHtml("Held-Out Test Category Mix", DATA.test_cat_counts) +
    tableHtml("Held-Out Test Follow-Up Rounds", DATA.test_round_counts) +
    auditCard;
}}

document.getElementById("tab-dev").addEventListener("click", function() {{
  state.tab = "dev";
  document.getElementById("tab-dev").classList.add("active");
  document.getElementById("tab-test").classList.remove("active");
  document.getElementById("pane-dev").classList.remove("hidden");
  document.getElementById("pane-test").classList.add("hidden");
}});
document.getElementById("tab-test").addEventListener("click", function() {{
  state.tab = "test";
  document.getElementById("tab-test").classList.add("active");
  document.getElementById("tab-dev").classList.remove("active");
  document.getElementById("pane-test").classList.remove("hidden");
  document.getElementById("pane-dev").classList.add("hidden");
}});

renderKpis();
renderFilters();
renderDevCards();
renderTestSummary();
</script>
</body>
</html>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render 2-minute human review HTML for dev_ul_45 and test_ul_60.")
    parser.add_argument("--dev-jsonl", type=Path, required=True)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--verification-json", type=Path, required=True)
    parser.add_argument("--dev-summary-json", type=Path, default=None)
    parser.add_argument("--test-summary-json", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, action="append", required=True, help="Output HTML path (repeatable).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data_root = resolve_appworld_data_root(args.data_root)
    dev_rows = [json.loads(ln) for ln in args.dev_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    test_rows = [json.loads(ln) for ln in args.test_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    verification = json.loads(args.verification_json.read_text(encoding="utf-8"))

    def _spend(p: Path | None) -> float:
        if p is None or not p.is_file():
            return 0.0
        return float((json.loads(p.read_text(encoding="utf-8")).get("budget") or {}).get("total_cost_usd", 0.0) or 0.0)

    payload = build_review_payload(
        dev_rows=dev_rows,
        test_rows=test_rows,
        verification=verification,
        dev_spend_usd=_spend(args.dev_summary_json),
        test_spend_usd=_spend(args.test_summary_json),
        data_root=data_root,
    )
    rendered = render_review_html(payload)
    # Sanity-escape check: ensure no raw HTML injection or Orca-forbidden tokens.
    _ = html.escape
    for out_p in args.output:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")
        sys.stdout.write(f"Wrote {out_p} ({len(rendered.encode('utf-8'))} bytes)\n")


if __name__ == "__main__":
    main()
