#!/usr/bin/env python
"""Write one review page for the mixed SFT training file: its distributions and a seeded sample of conversations."""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.schema import CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.datagen.balancer import (  # noqa: E402
    extract_app_topology,
    extract_discovery_mode,
    extract_task_action_kind,
)
from projects.appworld_ul.datagen.diversity import target_page_bucket  # noqa: E402
from projects.appworld_ul.scripts.build_train_mix import MANIFEST_FILE, TRAIN_FILE  # noqa: E402
from projects.appworld_ul.scripts.format_sft import estimate_tokens  # noqa: E402
from projects.appworld_ul.scripts.render_showcase_html import extract_think_and_prose  # noqa: E402

_SYNTHETIC = "appworld_ul"
_ASK_RE = re.compile(r"apis\.supervisor\.ask_user\s*\(")
_API_RE = re.compile(r"\bapis\.(?!api_docs\b|supervisor\b)[A-Za-z0-9_]+\.[A-Za-z0-9_]+\s*\(")
# Sample size per task type, plus the shortest and longest conversations and a few replay rows.
_PER_TYPE, _SHORTEST, _LONGEST, _REPLAY = 3, 2, 3, 3

_CSS = """
:root{--bg:#f6f5f1;--card:#fff;--ink:#1d1d1b;--muted:#6b6a65;--line:#e4e2dc;--agent:#eef3fb;--user:#f3f0e8;
--think:#f7f4ff;--obs:#fafaf7;--accent:#2f5d9e}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#1f1f1d;--ink:#ecebe7;--muted:#a3a19a;--line:#33322f;
--agent:#1d2633;--user:#2a2722;--think:#241f33;--obs:#1b1b1a;--accent:#8fb3ea}}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px}h3{font-size:15px;margin:0}
.muted{color:var(--muted)}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.bar{display:flex;align-items:center;gap:6px;font-size:12px}.bar span:first-child{flex:0 0 46%;overflow:hidden;
text-overflow:ellipsis;white-space:nowrap}.bar i{display:block;height:8px;background:var(--accent);border-radius:2px}
.conv{background:var(--card);border:1px solid var(--line);border-radius:8px;margin:14px 0;padding:10px 12px}
.meta{font-size:12px;color:var(--muted);margin:2px 0 8px}
.msg{border-radius:6px;padding:6px 9px;margin:6px 0;white-space:pre-wrap;word-break:break-word}
.user{background:var(--user)}.agent{background:var(--agent)}.think{background:var(--think);font-size:12.5px;
color:var(--muted)}.obs{background:var(--obs);border:1px solid var(--line);font:12px/1.45 ui-monospace,monospace}
pre{margin:4px 0;white-space:pre-wrap;word-break:break-word;font:12px/1.45 ui-monospace,monospace}
details summary{cursor:pointer;color:var(--muted);font-size:12px}
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mix", type=Path, required=True, help="The training-data folder build_train_mix.sh wrote.")
    parser.add_argument("--output", type=Path, default=None, help="Default: <mix>.review.html beside the mix folder.")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args(argv)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def describe_row(
    row: dict[str, Any], spec: CompiledTaskSpec | None, result: dict[str, Any] | None, run: str
) -> dict[str, Any]:
    """The review attributes of one training row; replay rows carry only their source and sizes."""
    msgs = row["messages"]
    agent = [m["content"] for m in msgs if m["role"] == "assistant"]
    info: dict[str, Any] = {
        "source": "synthetic" if row["source"] == _SYNTHETIC else row["source"].rsplit("/", 1)[-1],
        "category": row["category"],
        "agent_turns": len(agent),
        "user_sim_turns": sum(len(_ASK_RE.findall(a)) for a in agent),
        "api_calls": sum(len(_API_RE.findall(a)) for a in agent),
        "tokens": estimate_tokens(msgs)[1],
    }
    if spec is not None:
        pctx = spec.coarse_prompt.persona_context or {}
        native = [a.name for a in spec.world_ir.apps if a.name not in set(spec.borrowed_distractors)]
        info.update(
            run=run,
            apps=native,
            app_count=f"{len(native)}-app",
            topology=extract_app_topology(spec),
            action=extract_task_action_kind(spec),
            page=target_page_bucket(spec),
            discovery=extract_discovery_mode(spec),
            domain=spec.world_ir.domain,
            persona=str(pctx.get("preset") or "default"),
            country=str(pctx.get("region") or spec.world_ir.persona_card.region),
            grade=(
                f"solved={bool(result['tgc'])}, with the required asks={bool(result['i_tgc'])}, "
                f"clean={bool((result.get('hygiene') or {}).get('hygiene_clean'))}"
                if result
                else "no rollout record"
            ),
        )
    return info


def pick_samples(infos: list[dict[str, Any]], seed: int) -> list[int]:
    """Indices of the sampled rows: the shortest and longest synthetic ones, a few per task type, a few replay rows."""
    rng = random.Random(seed)
    synth = sorted(
        (i for i, r in enumerate(infos) if r["source"] == "synthetic"), key=lambda i: (infos[i]["agent_turns"], i)
    )
    picked = synth[:_SHORTEST] + synth[-_LONGEST:]
    for cat in sorted({infos[i]["category"] for i in synth}):
        pool = [i for i in synth if infos[i]["category"] == cat and i not in picked]
        # Spread each type's picks over its turn-length range: one from each quantile band.
        bands = [pool[k * len(pool) // _PER_TYPE : (k + 1) * len(pool) // _PER_TYPE] for k in range(_PER_TYPE)]
        picked += [rng.choice(b) for b in bands if b]
    for source in sorted({r["source"] for r in infos} - {"synthetic"}):
        replay = [i for i, r in enumerate(infos) if r["source"] == source]
        picked += rng.sample(replay, min(_REPLAY, len(replay)))
    return list(dict.fromkeys(picked))


def _bars(title: str, counts: Counter[Any], *, keep_order: bool = False) -> str:
    items = list(counts.items()) if keep_order else counts.most_common()
    top = max(counts.values()) if counts else 1
    total = sum(counts.values()) or 1
    rows = "".join(
        f'<div class="bar"><span title="{html.escape(str(k))}">{html.escape(str(k))}</span>'
        f'<i style="width:{max(2, int(120 * v / top))}px"></i>{v} ({v / total:.0%})</div>'
        for k, v in items
    )
    return f'<div class="card"><h3>{html.escape(title)}</h3>{rows}</div>'


def _histogram(title: str, values: list[int], edges: list[int]) -> str:
    bins = [(lo, hi - 1) for lo, hi in zip(edges, edges[1:], strict=False)] + [(edges[-1], None)]
    labels = [f"{lo}+" if top is None else (str(lo) if lo == top else f"{lo}–{top}") for lo, top in bins]
    counts = Counter(
        next(lab for (lo, top), lab in zip(bins, labels, strict=True) if lo <= v and (top is None or v <= top))
        for v in values
    )
    return _bars(title, Counter({lab: counts[lab] for lab in labels if counts[lab]}), keep_order=True)


def _token_weights_html(tw: dict[str, Any]) -> str:
    """Where the trained (assistant) tokens sit, since the loss averages over them and long rows weigh more."""
    types = "".join(
        f"<tr><td>{html.escape(cat)}</td><td>{v['token_share']:.1%}</td><td>{v['row_share']:.1%}</td></tr>"
        for cat, v in tw["by_task_type"].items()
    )
    parts = ", ".join(f"{k} {v:.1%}" for k, v in sorted(tw["share_by_part"].items(), key=lambda kv: -kv[1]))
    return (
        f"<h2>Token weight</h2><p>{tw['trained_tokens']:,} trained (assistant) tokens. The longest 10% of rows "
        f"hold {tw['share_from_longest_10pct_rows']:.1%} of them and the longest 25% hold "
        f"{tw['share_from_longest_25pct_rows']:.1%}. By part: {parts}.</p>"
        f"<table class='card'><tr><th>Task type</th><th>Trained-token share</th><th>Row share</th></tr>{types}</table>"
    )


def _render_conversation(row: dict[str, Any], info: dict[str, Any]) -> str:
    head = f"{info['category']} · {info['source']}"
    meta = [
        f"{info['agent_turns']} agent turns",
        f"{info['user_sim_turns']} user questions",
        f"~{info['tokens']:,} tokens",
    ]
    if "apps" in info:
        meta = [", ".join(info["apps"]), *meta, info["grade"], info["domain"], info["run"]]
    parts = [f'<div class="conv"><h3>{html.escape(head)}</h3><div class="meta">{html.escape(" · ".join(meta))}</div>']
    for m in row["messages"]:
        text = m["content"]
        if m["role"] == "system":
            continue
        if m["role"] == "assistant":
            think, prose, code = extract_think_and_prose(text)
            if think:
                parts.append(f'<div class="msg think"><b>Thinking</b>\n{html.escape(think)}</div>')
            calls = "\n".join(
                f"{c['function']['name']}({c['function']['arguments']})" for c in m.get("tool_calls") or ()
            )
            body = html.escape(prose) + "".join(f"<pre>{html.escape(c)}</pre>" for c in (code, calls) if c)
            parts.append(f'<div class="msg agent"><b>Agent</b>\n{body}</div>')
        elif m["role"] == "tool" or (info["source"] == "synthetic" and text.startswith("Observation")):
            parts.append(
                f'<details class="msg obs"><summary>Tool output ({len(text):,} chars)</summary>{html.escape(text)}</details>'
            )
        else:
            parts.append(f'<div class="msg user"><b>User</b>\n{html.escape(text)}</div>')
    return "".join(parts) + "</div>"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = _read_jsonl(args.mix / TRAIN_FILE)
    manifest = json.loads((args.mix / MANIFEST_FILE).read_text(encoding="utf-8"))
    specs: dict[str, CompiledTaskSpec] = {}
    results: dict[str, dict[str, Any]] = {}
    run_of: dict[str, str] = {}
    for run in manifest["runs"]:
        root = _REPO_ROOT / run["path"]
        for t in _read_jsonl(root / "gen/train.jsonl"):
            specs[t["task_id"]] = CompiledTaskSpec.model_validate_json(t["spec_json"])
            run_of[t["task_id"]] = run["name"]
        results.update({r["task_id"]: r for r in _read_jsonl(root / "rollout/results.jsonl")})
    infos = [
        describe_row(r, specs.get(r["task_id"]), results.get(r["task_id"]), run_of.get(r["task_id"], ""))
        if r["source"] == _SYNTHETIC
        else describe_row(r, None, None, "")
        for r in rows
    ]
    # The mix counted every row with the trained model's tokenizer; use that count over the character estimate.
    for row, info in zip(rows, infos, strict=True):
        info["tokens"] = manifest["row_tokens"].get(row["task_id"], info["tokens"])
    synth = [i for i in infos if i["source"] == "synthetic"]

    cards = [
        _bars("Source", Counter(i["source"] for i in infos)),
        _bars("Task type", Counter(i["category"] for i in infos)),
        _bars("Apps in the world (synthetic)", Counter(i["app_count"] for i in synth)),
        _bars("App chain (synthetic)", Counter(i["topology"] for i in synth)),
        _bars("Main action (synthetic)", Counter(i["action"] for i in synth)),
        _bars("Target position (synthetic)", Counter(i["page"] for i in synth)),
        _bars("Discovery mode (synthetic)", Counter(i["discovery"] for i in synth)),
        _bars("Persona style (synthetic)", Counter(i["persona"] for i in synth)),
        _bars("Country (synthetic)", Counter(i["country"] for i in synth)),
        _bars("Source run (synthetic)", Counter(i["run"] for i in synth)),
        _bars("Domain (synthetic)", Counter(i["domain"] for i in synth)),
        _histogram("Agent turns per row", [i["agent_turns"] for i in infos], [1, 3, 6, 9, 12, 15, 20]),
        _histogram("User questions per row (synthetic)", [i["user_sim_turns"] for i in synth], [0, 1, 2, 3, 4]),
        _histogram("API calls per row (synthetic)", [i["api_calls"] for i in synth], [0, 3, 6, 10, 15, 25]),
        _histogram(
            "Tokens per row", [i["tokens"] for i in infos], [0, 1000, 2000, 4000, 6000, 8000, 12000, 16000, 20000]
        ),
    ]
    fin = manifest["final"]
    rule = manifest["length_rule"]
    dropped = ", ".join(f"{d['id']} ({d['tokens']:,} tokens)" for d in rule["dropped_synthetic"]) or "none"
    system = next(
        (m["content"] for r in rows if r["source"] == _SYNTHETIC for m in r["messages"] if m["role"] == "system"), ""
    )
    sample = pick_samples(infos, args.seed)
    body = (
        f"<h1>SFT training mix review</h1><p class='muted'>{len(rows)} rows: {fin['synthetic_rows']} synthetic, "
        f"{fin['replay_rows']} UltraChat; UltraChat holds {fin['replay_token_share']:.1%} of the tokens. "
        f"Sample seed {args.seed}.</p><p>Length rule: rows over {rule['max_tokens']:,} tokens (the model's own "
        f"tokenizer and chat template) are dropped so training truncates nothing. Dropped: {html.escape(dropped)}. "
        f"Clean rows over each length: {html.escape(json.dumps(rule['clean_rows_over']))}.</p>"
        + _token_weights_html(manifest["token_weights"])
        + f"<h2>Distributions</h2><div class='grid'>{''.join(cards)}</div>"
        f"<h2>Agent system prompt (shared by every synthetic row)</h2><details class='msg obs'><summary>"
        f"{len(system):,} chars</summary>{html.escape(system)}</details>"
        f"<h2>{len(sample)} sampled conversations</h2>"
        + "".join(_render_conversation(rows[i], infos[i]) for i in sample)
    )
    page = (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
        f"content='width=device-width,initial-scale=1'><title>SFT mix review</title><style>{_CSS}</style></head>"
        f"<body><main>{body}</main></body></html>"
    )
    out = args.output or args.mix.with_name(args.mix.name + ".review.html")
    out.write_text(page, encoding="utf-8")
    sys.stdout.write(f"[review] {out} ({out.stat().st_size / 1e6:.2f} MB, {len(sample)} conversations)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
