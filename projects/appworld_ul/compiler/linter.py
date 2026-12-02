"""Deterministic Leak Linter and post-prose Oracle re-verification ($0)."""

import re
from dataclasses import dataclass, field

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST
from projects.appworld_ul.compiler.runtime import WorldRuntime
from projects.appworld_ul.compiler.schema import CompiledTaskSpec, WorldIR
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
        for num in re.findall(r"\b\d+(?:\.\d+)?\b", clause):
            if num not in prompt:
                report.add(
                    "DROPPED_VERBATIM_TOKEN", f"Prompt dropped threshold/number {num!r} from clause {clause!r}."
                )

    # 2. Winning-row distinguishing attribute & K leak guard
    allowed_surface = {t.lower() for t in task.coarse_prompt.required_verbatim_tokens} | {
        t.lower() for t in task.coarse_prompt.target_surface_terms
    }
    for leak_tok in task.forbidden_leak_tokens:
        if not leak_tok or leak_tok.lower() in allowed_surface:
            continue
        if _contains_token_boundary(prompt, leak_tok):
            report.add(
                "PROMPT_LEAKS_K_OR_WINNING_ATTR",
                f"Prompt leaked forbidden distinguishing/K token {leak_tok!r}.",
            )

    # Check if non-confirmation K answers leaked directly into prompt
    for kp in task.k_allowed:
        if kp.is_confirmation:
            continue
        for m in re.findall(r"\b[A-Z]{2,5}-\d+\b", kp.answer):
            if m.lower() not in allowed_surface and _contains_token_boundary(prompt, m):
                report.add(
                    "PROMPT_LEAKS_K_OR_WINNING_ATTR",
                    f"Prompt leaked target record ID {m!r} from K_allowed[{kp.item_id}].",
                )

    # 3. IR-jargon & AppWorld banlist guard
    texts_to_scan = (
        [prompt]
        + [k.question for k in (*task.k_allowed, *task.k_prohibited)]
        + [k.answer for k in (*task.k_allowed, *task.k_prohibited)]
    )
    for txt in texts_to_scan:
        for jargon in _IR_JARGON_TOKENS:
            if jargon in txt:
                report.add("IR_JARGON_LEAK", f"Internal compiler jargon {jargon!r} appeared in user-facing text.")
    for app in task.world_ir.apps:
        if app.name.lower() in APPWORLD_BANLIST:
            report.add("APPWORLD_BANLIST_LEAK", f"World includes banned AppWorld app name {app.name!r}.")
    for banned in APPWORLD_BANLIST:
        if _contains_token_boundary(prompt, banned):
            report.add("APPWORLD_BANLIST_LEAK", f"Prompt references banned AppWorld name {banned!r}.")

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
