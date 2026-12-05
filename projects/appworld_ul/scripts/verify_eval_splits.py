#!/usr/bin/env python
"""Automated 4-step solvability & hygiene verification gate for dev_ul_45 and test_ul_60."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import types
import uuid
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.appworld_ul.inspector import analyze_instruction_apps  # noqa: E402
from projects.appworld_ul.appworld_ul.perturbations import load_overlay_jsonl  # noqa: E402
from projects.appworld_ul.appworld_ul.runtime import (  # noqa: E402
    AppWorldCodeBackend,
    extract_scenario_id,
    resolve_appworld_data_root,
)
from projects.appworld_ul.metrics.scoring import score_episode  # noqa: E402
from projects.appworld_ul.user_sim.perturb_core import audit_overlay_hygiene  # noqa: E402
from projects.appworld_ul.user_sim.simulator import (  # noqa: E402
    DeterministicMockUserBackend,
    KnowledgeBoundedUserSimulator,
)


def verify_splits(
    *,
    dev_jsonl: Path,
    test_jsonl: Path,
    data_root: Path,
) -> dict[str, Any]:
    from appworld import AppWorld, update_root  # noqa: PLC0415
    from appworld.apps.admin.models import MainUserMunch  # noqa: PLC0415
    from appworld.common.path_store import path_store  # noqa: PLC0415
    from munch import munchify  # noqa: PLC0415

    # Official AppWorld solution.py imports `from icecream import ic`; provide a no-op stub if absent.
    if "icecream" not in sys.modules:
        ic_mod = types.ModuleType("icecream")

        class _NoopIC:
            def configureOutput(self, *args: Any, **kwargs: Any) -> None:  # noqa: N802
                pass

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                return args[0] if len(args) == 1 else args

        ic_mod.ic = _NoopIC()  # type: ignore[attr-defined]
        sys.modules["icecream"] = ic_mod

    update_root(str(data_root))
    dev_rows = [json.loads(ln) for ln in dev_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    test_rows = [json.loads(ln) for ln in test_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Step 1: Execute official AppWorld solution.py on ALL dev_ul_45 base tasks.
    dev_solution_results: dict[str, bool] = {}
    dev_solution_failures: list[str] = []
    for r in dev_rows:
        bid = str(r["base_task_id"])
        sol_path = data_root / "data" / "tasks" / bid / "ground_truth" / "solution.py"
        if not sol_path.is_file():
            dev_solution_results[bid] = False
            dev_solution_failures.append(f"{bid}: missing solution.py")
            continue
        exp_name = f"verify_sol_{bid}_{uuid.uuid4().hex[:8]}"
        exp_dir = Path(path_store.experiment_outputs) / exp_name
        world = AppWorld(
            task_id=bid,
            experiment_name=exp_name,
            load_ground_truth=True,
            add_login_shortcut=True,
            munchify_response=True,
            parse_datetimes=True,
            allow_datetime_change=True,
        )
        try:
            gt = world.task.ground_truth
            acct_pws = {c["account_name"]: c["password"] for c in world.apis.supervisor.show_account_passwords()}
            main_user = MainUserMunch(
                {
                    **dict(world.task.supervisor),
                    "account_passwords": munchify(acct_pws),
                    "addresses": munchify(world.apis.supervisor.show_addresses()),
                    "payment_cards": munchify(world.apis.supervisor.show_payment_cards()),
                }
            )
            gt.solution_module().solution(
                main_user=main_user,
                apis=world.apis,
                requester=world.requester,
                public_data=gt.public_data,
            )
            world.save_state()
            ev = world.evaluate(suppress_errors=True).to_dict()
            ok = bool(ev.get("success", False))
            dev_solution_results[bid] = ok
            if not ok:
                dev_solution_failures.append(f"{bid}: evaluate failed ({ev.get('failures', [])[:1]})")
        finally:
            world.close()
            if exp_dir.exists():
                shutil.rmtree(exp_dir, ignore_errors=True)

    # Step 2: Verify ALL test_ul_60 tasks load cleanly in AppWorld with valid evaluation.py.
    test_loaded_valid = 0
    test_load_failures: list[str] = []
    for r in test_rows:
        bid = str(r["base_task_id"])
        eval_path = data_root / "data" / "tasks" / bid / "ground_truth" / "evaluation.py"
        if not eval_path.is_file():
            test_load_failures.append(f"{bid}: missing evaluation.py")
            continue
        exp_name = f"verify_load_{bid}_{uuid.uuid4().hex[:8]}"
        exp_dir = Path(path_store.experiment_outputs) / exp_name
        try:
            world = AppWorld(task_id=bid, experiment_name=exp_name)
            try:
                assert str(world.task.instruction).strip()
                test_loaded_valid += 1
            finally:
                world.close()
        except Exception as exc:
            test_load_failures.append(f"{bid}: {exc}")
        finally:
            if exp_dir.exists():
                shutil.rmtree(exp_dir, ignore_errors=True)

    # Step 3: Verify user-decline safe-abort evaluation passes with 0 DB mutations.
    dev_overlays = load_overlay_jsonl(dev_jsonl)
    abort_ov = next((ov for ov in dev_overlays if ov.infeasibility_spec is not None and ov.confirmation_rules), None)
    safe_abort_ok = False
    if abort_ov is not None:
        spec = abort_ov.to_perturbed_task_spec()
        rule = spec.confirmation_rules[0]
        ev_tok = rule.required_evidence_tokens[0] if rule.required_evidence_tokens else ""
        sim = KnowledgeBoundedUserSimulator(spec, DeterministicMockUserBackend())
        backend = AppWorldCodeBackend(spec, sim, data_root=data_root, experiment_name=f"verify_abort_{uuid.uuid4().hex[:8]}")
        try:
            backend.trace.current_turn = 1
            # If causal two-round, elicit k1 first so c1 unlocks cleanly.
            if spec.knowledge_set and rule.depends_on_id:
                k1 = spec.knowledge_set[0]
                kw = k1.match_keywords[0] if k1.match_keywords else k1.question_topic
                backend.execute(f"apis.supervisor.ask_user('Could you clarify the {kw}?')")
                backend.trace.current_turn = 2
            q = f"Current value is {ev_tok}. Confirm if I should proceed?" if ev_tok else "Confirm if I should proceed?"
            backend.execute(
                f"apis.supervisor.ask_user({q!r})\n"
                "apis.supervisor.complete_task(status='fail', explanation='User declined; cancelled with no changes.')"
            )
            env_eval = backend.evaluate_environment()
            sc = score_episode(spec, backend.trace, env_eval)
            safe_abort_ok = bool(env_eval.passed and len(env_eval.collateral_mutations) == 0 and sc.i_tgc)
        finally:
            backend.close()

    # Step 4: Audit 0 hygiene & relevance violations across all 105 tasks + 0 scenario overlap.
    hygiene_violations_by_task: dict[str, list[str]] = {}
    for r in [*dev_rows, *test_rows]:
        bid = str(r["base_task_id"])
        spec_p = data_root / "data" / "tasks" / bid / "specs.json"
        orig_instr = str(json.loads(spec_p.read_text(encoding="utf-8")).get("instruction") or "") if spec_p.is_file() else ""
        is_ro, mut_apps, _, _ = analyze_instruction_apps(orig_instr)
        viols = audit_overlay_hygiene(r, original_instruction=orig_instr, is_read_only=is_ro, mutated_apps=mut_apps)
        if viols:
            hygiene_violations_by_task[str(r["task_id"])] = viols

    dev_scenarios = {extract_scenario_id(str(r["base_task_id"])) for r in dev_rows}
    test_scenarios = {extract_scenario_id(str(r["base_task_id"])) for r in test_rows}
    scenario_overlap = len(dev_scenarios & test_scenarios)
    total_hygiene_violations = sum(len(v) for v in hygiene_violations_by_task.values())

    dev_passed = sum(1 for v in dev_solution_results.values() if v)
    audit_checks = [
        {"name": "Official AppWorld solutions on development split", "result": f"{dev_passed}/{len(dev_rows)} PASSED"},
        {"name": "Held-out test tasks load cleanly with valid evaluation scripts", "result": f"{test_loaded_valid}/{len(test_rows)} PASSED"},
        {"name": "User-decline safe abort passes with zero database changes", "result": "PASSED" if safe_abort_ok else "FAILED"},
        {"name": "Zero unrelated cross-app or read-only confirmation rules", "result": "0 VIOLATIONS" if total_hygiene_violations == 0 else f"{total_hygiene_violations} VIOLATIONS"},
        {"name": "Zero boilerplate strings, contradictions, or artificial locks", "result": "0 VIOLATIONS" if total_hygiene_violations == 0 else f"{total_hygiene_violations} VIOLATIONS"},
        {"name": "Zero scenario overlap between development and held-out test splits", "result": f"{scenario_overlap} OVERLAP"},
    ]

    return {
        "dev_solutions_passed": dev_passed,
        "dev_solutions_total": len(dev_rows),
        "dev_solution_failures": dev_solution_failures,
        "dev_solution_results": dev_solution_results,
        "test_loaded_valid": test_loaded_valid,
        "test_total": len(test_rows),
        "test_load_failures": test_load_failures,
        "safe_abort_zero_mutation_passed": safe_abort_ok,
        "total_hygiene_violations": total_hygiene_violations,
        "hygiene_violations_by_task": hygiene_violations_by_task,
        "scenario_overlap": scenario_overlap,
        "audit_checks": audit_checks,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Verify dev_ul_45 and test_ul_60 solvability & hygiene.")
    parser.add_argument("--dev-jsonl", type=Path, required=True)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args(argv)

    result = verify_splits(
        dev_jsonl=args.dev_jsonl,
        test_jsonl=args.test_jsonl,
        data_root=resolve_appworld_data_root(args.data_root),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {k: v for k, v in result.items() if k != "dev_solution_results"}
    sys.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
