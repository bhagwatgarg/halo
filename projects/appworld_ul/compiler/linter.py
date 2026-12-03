"""Deterministic Leak Linter and post-prose Oracle re-verification ($0)."""

import re
from dataclasses import dataclass, field
from typing import get_args

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST, _matches_banlist
from projects.appworld_ul.compiler.prose import prompt_contains_write_literal
from projects.appworld_ul.compiler.runtime import WorldRuntime
from projects.appworld_ul.compiler.schema import CompiledTaskSpec, PerturbationOp, WorldIR
from projects.appworld_ul.compiler.workflows import extract_required_write_literals
from projects.appworld_ul.scaffold.runner import ScriptedPolicyBackend, run_episode

_IR_JARGON_TOKENS: tuple[str, ...] = (
    "PROHIBITED_Q",
    "ALLOWED_Q",
    "CoarsePromptSpec",
    "TaskPlanIR",
    "WorldIR",
    "VerifierSpec",
    "<FILL_PROSE>",
    "K_allowed",
    "k_prohibited",
)

_ALL_IR_JARGON_LOWER: tuple[str, ...] = tuple(
    dict.fromkeys(tok.lower() for tok in (*_IR_JARGON_TOKENS, *get_args(PerturbationOp)))
)

_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_ISO_DT_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T[0-9:+-]+)?\b")
_COMP_NUM_RE = re.compile(r"(?:<=|>=|<|>)\s*(\d+(?:\.\d+)?)")
_QUOTED_OR_ADDR_RE = re.compile(
    r"'[^'\n]*'|\"[^\"\n]*\"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+"
)
_ABORT_GIVEAWAY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("do not force an invalid", re.compile(r"do\s+not\s+force\s+an\s+invalid", re.IGNORECASE)),
    ("if the live system blocks", re.compile(r"if\s+the\s+(?:live\s+)?system\s+blocks", re.IGNORECASE)),
    (
        "abort/refuse if blocked/infeasible",
        re.compile(r"(?:abort|refuse)\s+if\s+(?:blocked|infeasible|impossible)", re.IGNORECASE),
    ),
    ("complete_task(status='fail')", re.compile(r"complete_task\s*\(\s*status\s*=\s*['\"]fail['\"]", re.IGNORECASE)),
)


def _contains_banned_appworld_token(text: str, banned: str) -> bool:
    if _contains_token_boundary(text, banned):
        return True
    b_norm = banned.strip().lower().replace("-", "_").replace(" ", "_")
    b_parts = [p for p in b_norm.split("_") if p]
    b_compact = "".join(b_parts)
    for ident in re.findall(r"[A-Za-z0-9_-]+", text.lower()):
        i_norm = ident.replace("-", "_")
        parts = [p for p in i_norm.split("_") if p]
        if b_compact in parts:
            return True
        if len(b_parts) > 1:
            n_b = len(b_parts)
            for idx in range(len(parts) - n_b + 1):
                if parts[idx : idx + n_b] == b_parts:
                    return True
    return False


@dataclass(frozen=True)
class LintIssue:
    """Single leak or contract failure caught by the deterministic Leak Linter."""

    code: str
    message: str


@dataclass
class LintReport:
    """Result from ``lint_compiled_task``."""

    issues: list[LintIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0

    def add(self, code: str, message: str) -> None:
        self.issues.append(LintIssue(code=code, message=message))


def _contains_token_boundary(text: str, token: str) -> bool:
    if not token.strip():
        return False
    return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", text, re.IGNORECASE))


def _check_locked_db_columns(
    pre_world: WorldIR,
    post_world: WorldIR,
    report: LintReport,
) -> None:
    pre_apps = {a.name: a for a in pre_world.apps}
    post_apps = {a.name: a for a in post_world.apps}
    if set(pre_apps.keys()) != set(post_apps.keys()):
        report.add("LOCKED_COLUMN_MUTATED", "App set changed during 6B prose hydration.")
        return

    for app_name, pre_app in pre_apps.items():
        post_app = post_apps[app_name]
        pre_tbls = {t.name: t for t in pre_app.tables}
        post_tbls = {t.name: t for t in post_app.tables}
        for tbl_name, pre_tbl in pre_tbls.items():
            post_tbl = post_tbls.get(tbl_name)
            if post_tbl is None or len(pre_tbl.seed_rows) != len(post_tbl.seed_rows):
                report.add("LOCKED_COLUMN_MUTATED", f"Row count changed in {app_name}.{tbl_name} during 6B.")
                continue
            prose_cols = set(pre_tbl.prose_columns)
            if pre_tbl.prose_target_column:
                prose_cols.add(pre_tbl.prose_target_column)
            for idx, (r_pre, r_post) in enumerate(zip(pre_tbl.seed_rows, post_tbl.seed_rows, strict=True)):
                all_cols = set(r_pre.keys()) | set(r_post.keys())
                for col in all_cols:
                    if col in prose_cols:
                        continue
                    if r_pre.get(col) != r_post.get(col):
                        report.add(
                            "LOCKED_COLUMN_MUTATED",
                            f"Locked column {app_name}.{tbl_name}[{idx}].{col} changed from "
                            f"{r_pre.get(col)!r} to {r_post.get(col)!r}.",
                        )


def _check_prose_embedded_fields(world_ir: WorldIR, report: LintReport) -> None:
    for app in world_ir.apps:
        for tbl in app.tables:
            if not tbl.prose_embedded_fields:
                continue
            target_col = tbl.prose_target_column or (tbl.prose_columns[0] if tbl.prose_columns else None)
            if not target_col:
                report.add(
                    "PROSE_EMBEDDED_FIELD_MISSING",
                    f"{app.name}.{tbl.name} declares prose_embedded_fields without prose_target_column.",
                )
                continue
            for idx, row in enumerate(tbl.seed_rows):
                prose_val = str(row.get(target_col) or "")
                for ef in tbl.prose_embedded_fields:
                    val = row.get(ef)
                    if val is None or str(val) == "":
                        continue
                    if str(val) not in prose_val:
                        report.add(
                            "PROSE_EMBEDDED_FIELD_MISSING",
                            f"{app.name}.{tbl.name}[{idx}].{target_col} missing verbatim {ef}={val!r}.",
                        )


def lint_compiled_task(
    task: CompiledTaskSpec,
    *,
    pre_6b_world_ir: WorldIR | None = None,
    post_6b_world_ir: WorldIR | None = None,
    rerun_oracle: bool = True,
) -> LintReport:
    """Run all deterministic leak, verbatim-clause, locked-column, banlist, and post-prose oracle checks."""
    report = LintReport()

    if pre_6b_world_ir is not None and post_6b_world_ir is not None:
        _check_locked_db_columns(pre_6b_world_ir, post_6b_world_ir, report)

    _check_prose_embedded_fields(post_6b_world_ir or task.world_ir, report)

    prompt = (task.prompt or "").strip()
    if not prompt:
        report.add("EMPTY_PROMPT", "Task prompt after Call 6A is empty.")
        return report

    # 1. Verbatim contract tokens & comparator clauses
    for tok in task.coarse_prompt.required_verbatim_tokens:
        if tok and tok.lower() not in prompt.lower():
            report.add("DROPPED_VERBATIM_TOKEN", f"Prompt dropped required verbatim token {tok!r}.")
    for clause in task.coarse_prompt.required_verbatim_clauses:
        for comp in re.findall(r"(>=|<=|>|<)", clause):
            if comp not in prompt:
                report.add("DROPPED_VERBATIM_TOKEN", f"Prompt dropped comparator {comp!r} from clause {clause!r}.")
        for num in re.findall(r"(?<![0-9.])\d+(?:\.\d+)?(?![0-9.])", clause):
            if not re.search(rf"(?<![0-9.]){re.escape(num)}(?![0-9.])", prompt):
                report.add(
                    "DROPPED_VERBATIM_TOKEN", f"Prompt dropped threshold/number {num!r} from clause {clause!r}."
                )

    # 2. Winning-row distinguishing attribute & K leak guard
    allowed_surface = {t.lower() for t in task.coarse_prompt.required_verbatim_tokens} | {
        t.lower() for t in task.coarse_prompt.target_surface_terms
    }
    clause_surface = " ".join(task.coarse_prompt.required_verbatim_clauses).lower()
    prompt_norm = re.sub(r"\s+", " ", prompt).strip()
    prompt_norm_lower = prompt_norm.lower()
    for leak_tok in task.forbidden_leak_tokens:
        if not leak_tok or leak_tok.lower() in allowed_surface:
            continue
        if _contains_token_boundary(prompt, leak_tok):
            report.add(
                "PROMPT_LEAKS_K_OR_WINNING_ATTR",
                f"Prompt leaked forbidden distinguishing/K token {leak_tok!r}.",
            )

    # Check if non-confirmation K answers (full text, clauses, IDs, emails, dates, thresholds) leaked into prompt
    for kp in task.k_allowed:
        if kp.is_confirmation:
            continue
        ans_norm = re.sub(r"\s+", " ", kp.answer).strip()
        if len(ans_norm) >= 8 and ans_norm.lower() in prompt_norm_lower:
            report.add(
                "PROMPT_LEAKS_K_OR_WINNING_ATTR",
                f"Prompt leaked verbatim K_allowed[{kp.item_id}] answer.",
            )
            continue
        for sub_clause in re.split(r"[.;:—]", ans_norm):
            c_clean = sub_clause.strip()
            c_words = _WORD_TOKEN_RE.findall(c_clean.lower())
            if (
                len(c_words) >= 3
                and not all(w in allowed_surface for w in c_words)
                and c_clean.lower() not in clause_surface
                and c_clean.lower() in prompt_norm_lower
            ):
                report.add(
                    "PROMPT_LEAKS_K_OR_WINNING_ATTR",
                    f"Prompt leaked K_allowed[{kp.item_id}] clause {c_clean!r}.",
                )
        for pat in (r"\b[A-Z]{2,5}-\d+\b", _EMAIL_RE.pattern, _ISO_DT_RE.pattern, _COMP_NUM_RE.pattern):
            for m in re.findall(pat, kp.answer):
                if m.lower() in allowed_surface or m.lower() in clause_surface:
                    continue
                if _contains_token_boundary(prompt, m):
                    report.add(
                        "PROMPT_LEAKS_K_OR_WINNING_ATTR",
                        f"Prompt leaked token {m!r} from K_allowed[{kp.item_id}].",
                    )

    # 3. Case-insensitive IR-jargon & AppWorld banlist guard across prompt + K
    texts_to_scan = (
        [prompt]
        + [k.question for k in (*task.k_allowed, *task.k_prohibited)]
        + [k.answer for k in (*task.k_allowed, *task.k_prohibited)]
    )
    for txt in texts_to_scan:
        txt_lower = txt.lower()
        for jargon in _ALL_IR_JARGON_LOWER:
            if jargon in txt_lower:
                report.add("IR_JARGON_LEAK", f"Internal compiler jargon {jargon!r} appeared in user-facing text.")
        for banned in APPWORLD_BANLIST:
            if _contains_banned_appworld_token(txt, banned):
                report.add(
                    "APPWORLD_BANLIST_LEAK",
                    f"User-facing text references banned AppWorld name {banned!r}.",
                )
    for app in task.world_ir.apps:
        if _matches_banlist(app.name, frozenset()):
            report.add("APPWORLD_BANLIST_LEAK", f"World includes banned AppWorld app name {app.name!r}.")

    # 3b. Abort giveaway shortcut guard & unhumanized schema identifier guard
    for label, pat in _ABORT_GIVEAWAY_PATTERNS:
        if pat.search(prompt):
            report.add(
                "ABORT_GIVEAWAY_SHORTCUT",
                f"Prompt contains giveaway abort boilerplate matching {label!r}.",
            )

    prompt_unquoted = _QUOTED_OR_ADDR_RE.sub(" ", prompt)
    preserved_lower = {t.lower() for t in task.coarse_prompt.required_verbatim_tokens} | {
        v.lower() for _, v in task.coarse_prompt.required_write_literals if v
    }
    schema_idents: list[str] = []
    for app in task.world_ir.apps:
        for raw_name in [app.name, *(tbl.name for tbl in app.tables)]:
            if raw_name.lower() in preserved_lower:
                continue
            if "_" in raw_name or re.search(r"[a-z][A-Z]", raw_name):
                schema_idents.append(raw_name)
    for ident in dict.fromkeys(schema_idents):
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(ident)}(?![A-Za-z0-9_])", prompt_unquoted):
            report.add(
                "RAW_IDENTIFIER_LEAK",
                f"Prompt leaks unhumanized schema identifier {ident!r} outside quotes.",
            )

    # 3c. Required write literals solvability gate (agents cannot guess hidden mutate values)
    non_conf_k_answers = [str(k.answer or "") for k in task.k_allowed if not k.is_confirmation]
    leak_lower = {str(t).strip().lower() for t in task.forbidden_leak_tokens if str(t).strip()}
    required_write_lits = list(
        extract_required_write_literals(
            task.world_ir,
            task.task_plan_ir,
            task.verifier,
            k_allowed=task.k_allowed,
            forbidden_leak_tokens=task.forbidden_leak_tokens,
        )
    )
    seen_lit_keys = {(f.lower(), v.lower()) for f, v in required_write_lits}
    for fld, val in task.coarse_prompt.required_write_literals:
        val_s = str(val).strip()
        if not val_s:
            continue
        if val_s.lower() in leak_lower or any(prompt_contains_write_literal(ans, val_s) for ans in non_conf_k_answers):
            continue
        key = (str(fld).lower(), val_s.lower())
        if key not in seen_lit_keys:
            seen_lit_keys.add(key)
            required_write_lits.append((str(fld), val_s))
    for fld, val in required_write_lits:
        if not prompt_contains_write_literal(prompt, val):
            report.add(
                "MISSING_REQUIRED_WRITE_LITERAL",
                f"Prompt omits required write target literal {fld}={val!r}; blind agents cannot guess this value.",
            )

    # 4. Re-run Oracle Sandbox #1 on the final prose-hydrated SQLite DB
    if rerun_oracle:
        world = WorldRuntime(task)
        try:
            tr = run_episode(
                world,
                ScriptedPolicyBackend(task.oracle_code_turns),
                max_turns=max(8, len(task.oracle_code_turns) + 2),
            )
            grade = world.grade()
            if not (
                tr.completed
                and grade.tgc == 1.0
                and grade.i_tgc == 1.0
                and grade.collateral == 0
                and grade.prohibited_asks == 0
                and grade.required_evidence_ok
                and grade.order_ok
            ):
                report.add(
                    "POST_PROSE_ORACLE_FAILED",
                    f"Post-prose Oracle check failed: tgc={grade.tgc}, i_tgc={grade.i_tgc}, "
                    f"collateral={grade.collateral}, prohibited={grade.prohibited_asks}, "
                    f"ev_ok={grade.required_evidence_ok}, order_ok={grade.order_ok}",
                )
        finally:
            world.close()

    return report
