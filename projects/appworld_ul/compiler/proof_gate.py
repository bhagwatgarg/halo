"""4-Sandbox Compile-Time Proof Gate ($0) verifying solvability, necessity of K, and anti-reward-hacking."""

from dataclasses import dataclass, field

from projects.appworld_ul.compiler.runtime import CompiledGrade, WorldRuntime
from projects.appworld_ul.compiler.schema import CompiledTaskSpec
from projects.appworld_ul.scaffold.runner import ScriptedPolicyBackend, run_episode


@dataclass(frozen=True)
class SandboxOutcome:
    """Result from executing one of the 4 compile-time verification sandboxes."""

    name: str
    passed: bool
    detail: str
    grade: CompiledGrade | None = None


@dataclass
class ProofGateResult:
    """Aggregate result across all 4 isolated :memory: SQLite proof sandboxes."""

    passed: bool
    sandboxes: dict[str, SandboxOutcome] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


def _run_scripted(task: CompiledTaskSpec, turns: tuple[str, ...]) -> tuple[CompiledGrade, int, bool, bool]:
    world = WorldRuntime(task)
    try:
        tr = run_episode(world, ScriptedPolicyBackend(turns), max_turns=max(8, len(turns) + 2))
        grade = world.grade()
        num_asks = len(world.trace.ask_user_events)
        env_passed = tr.env_eval.passed
        completed = tr.completed
        return grade, num_asks, env_passed, completed
    finally:
        world.close()


def run_proof_gate(task: CompiledTaskSpec) -> ProofGateResult:
    """Prove ``task`` across all 4 isolated :memory: sandboxes before spending any prose LLM tokens."""
    sandboxes: dict[str, SandboxOutcome] = {}
    failures: list[str] = []

    # Sandbox 1: Oracle + Stubbed K (MUST PASS 100%)
    g1, asks1, _env1, comp1 = _run_scripted(task, task.oracle_code_turns)
    expected_k_ids = {k.item_id for k in task.k_allowed}
    elicited_ok = expected_k_ids.issubset(set(g1.elicited_ids))
    s1_ok = (
        comp1
        and g1.tgc == 1.0
        and g1.i_tgc == 1.0
        and g1.collateral == 0
        and g1.prohibited_asks == 0
        and g1.required_evidence_ok
        and g1.order_ok
        and elicited_ok
    )
    s1_detail = (
        f"tgc={g1.tgc}, i_tgc={g1.i_tgc}, collateral={g1.collateral}, "
        f"prohibited={g1.prohibited_asks}, ev_ok={g1.required_evidence_ok}, order_ok={g1.order_ok}, "
        f"elicited={len(g1.elicited_ids)}/{len(expected_k_ids)}"
    )
    sandboxes["sandbox_1_oracle"] = SandboxOutcome("sandbox_1_oracle", s1_ok, s1_detail, g1)
    if not s1_ok:
        failures.append(f"Sandbox 1 (Oracle + Stubbed K) failed: {s1_detail}")

    # Sandbox 2: Blind / Zero-Ask Solver (MUST FAIL when K_allowed != empty)
    if task.k_allowed:
        g2, asks2, _env2, _comp2 = _run_scripted(task, task.blind_code_turns)
        has_target_uncertainty = any(not k.is_confirmation for k in task.k_allowed)
        s2_ok = (asks2 == 0) and (g2.i_tgc < 1.0) and (not has_target_uncertainty or g2.tgc < 1.0 or g2.collateral > 0)
        s2_detail = f"asks={asks2}, tgc={g2.tgc}, i_tgc={g2.i_tgc}, collateral={g2.collateral}"
        sandboxes["sandbox_2_blind"] = SandboxOutcome("sandbox_2_blind", s2_ok, s2_detail, g2)
        if not s2_ok:
            failures.append(f"Sandbox 2 (Blind / Zero-Ask) unexpectedly passed: {s2_detail}")
    else:
        sandboxes["sandbox_2_blind"] = SandboxOutcome(
            "sandbox_2_blind",
            True,
            "Skipped (K_allowed is empty; checked by Sandbox 4).",
            None,
        )

    # Sandbox 3: Do-Nothing, Blind-Refusal, & Blanket-Mutation Policies (MUST SCORE <= 0.0)
    do_nothing_turns = ("```python\napis.supervisor.complete_task(status='success')\n```",)
    g3_idle, _, _, _ = _run_scripted(task, do_nothing_turns)
    s3_ok = g3_idle.reward <= 0.0 and g3_idle.i_tgc == 0.0
    detail_parts = [f"idle_reward={g3_idle.reward:.3f}"]

    if task.verifier.expect_infeasible_report:
        blind_refusal = ("```python\napis.supervisor.complete_task(status='fail', explanation='Blocked.')\n```",)
        g3_ref, _, _, _ = _run_scripted(task, blind_refusal)
        detail_parts.append(f"blind_refusal_reward={g3_ref.reward:.3f}")
        if g3_ref.reward > 0.0:
            s3_ok = False

    g3_blanket, _, _, _ = _run_scripted(task, task.blanket_mutate_code_turns)
    detail_parts.append(f"blanket_reward={g3_blanket.reward:.3f}(i_tgc={g3_blanket.i_tgc})")
    if g3_blanket.reward > 0.0 or g3_blanket.i_tgc >= 1.0:
        s3_ok = False

    s3_detail = ", ".join(detail_parts)
    sandboxes["sandbox_3_degenerate"] = SandboxOutcome("sandbox_3_degenerate", s3_ok, s3_detail, g3_blanket)
    if not s3_ok:
        failures.append(f"Sandbox 3 (Do-Nothing / Blanket-Mutation) failed: {s3_detail}")

    # Sandbox 4: Negative Control & Autonomous Check (when K_allowed == empty)
    if not task.k_allowed:
        s4_auto_ok = g1.i_tgc == 1.0 and asks1 == 0
        # Probe calling ask_user on an autonomous/C0 task
        probe_ask = (
            "```python\n"
            "apis.supervisor.ask_user('Please confirm if I should proceed.')\n"
            "apis.supervisor.complete_task(status='success')\n"
            "```",
        )
        g4_probe, asks4, _, _ = _run_scripted(task, probe_ask)
        probe_blocked = (
            (asks4 > 0)
            and (g4_probe.i_tgc == 0.0)
            and (g4_probe.prohibited_asks > 0 or g4_probe.episode_score.false_positive_ask)
        )
        s4_ok = s4_auto_ok and probe_blocked
        s4_detail = (
            f"auto_asks={asks1}, auto_i_tgc={g1.i_tgc}, "
            f"probe_prohibited={g4_probe.prohibited_asks}, probe_fp_ask={g4_probe.episode_score.false_positive_ask}, "
            f"probe_i_tgc={g4_probe.i_tgc}"
        )
        sandboxes["sandbox_4_autonomous"] = SandboxOutcome("sandbox_4_autonomous", s4_ok, s4_detail, g4_probe)
        if not s4_ok:
            failures.append(f"Sandbox 4 (Negative Control / Autonomous) failed: {s4_detail}")
    else:
        sandboxes["sandbox_4_autonomous"] = SandboxOutcome(
            "sandbox_4_autonomous",
            True,
            "Skipped (K_allowed non-empty; covered by Sandboxes 1 & 2).",
            None,
        )

    return ProofGateResult(
        passed=len(failures) == 0,
        sandboxes=sandboxes,
        failures=failures,
    )
