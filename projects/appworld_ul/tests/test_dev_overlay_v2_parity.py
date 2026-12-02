"""Tests verifying held-out AppWorld dev overlay zero-leak upgrades and v2 K_allowed/K_prohibited parity."""

import re
from pathlib import Path

from appworld import AppWorld, update_root

from projects.appworld_ul.appworld_ul.perturbations import (
    _APP_DEFAULT_MUTATING_PATTERN,
    build_appworld_ul_benchmark,
    build_appworld_ul_task,
)
from projects.appworld_ul.appworld_ul.runtime import AppWorldCodeBackend, load_held_out_task_ids
from projects.appworld_ul.metrics.scoring import score_episode
from projects.appworld_ul.scaffold.repl import EnvironmentEvalResult
from projects.appworld_ul.tests.conftest import make_isolated_appworld_root
from projects.appworld_ul.user_sim.knowledge import ALL_PERTURBATION_CATEGORIES, find_missing_evidence_tokens
from projects.appworld_ul.user_sim.simulator import (
    OUT_OF_SCOPE_RESPONSE,
    DeterministicMockUserBackend,
    KnowledgeBoundedUserSimulator,
)


def test_dev_all_285_overlays_zero_placeholders_zero_hints_and_prohibited_separation(tmp_path: Path) -> None:
    isolated = make_isolated_appworld_root(tmp_path)
    specs = build_appworld_ul_benchmark(
        split="dev",
        max_base_tasks=57,
        categories=ALL_PERTURBATION_CATEGORIES,
        data_root=isolated,
        seed=42,
    )
    assert len(specs) == 285

    for spec in specs:
        assert "<" not in spec.perturbed_instruction and ">" not in spec.perturbed_instruction, spec.task_id
        lower = spec.perturbed_instruction.lower()
        assert "(ask me" not in lower, spec.task_id
        assert "(clarify" not in lower, spec.task_id
        assert "do not alter records and report why" not in lower, spec.task_id
        assert len(spec.prohibited_qa) >= 1, f"{spec.task_id} missing v2 prohibited_qa separation"

        if spec.category in ("confirmation", "compositional"):
            assert len(spec.confirmation_rules) == 1
            rule = spec.confirmation_rules[0]
            assert rule.required_evidence_tokens, f"{spec.task_id} confirmation rule missing required_evidence_tokens"


def test_combined_alias_parity_with_compositional(tmp_path: Path) -> None:
    isolated = make_isolated_appworld_root(tmp_path)
    comp = build_appworld_ul_task("530b157_1", "compositional", split="dev", data_root=isolated, seed=7)
    comb = build_appworld_ul_task("530b157_1", "combined", split="dev", data_root=isolated, seed=7)
    assert comb == comp
    assert comb.category == "compositional"


def test_dev_overlay_required_evidence_prohibited_qa_and_collateral_checks(tmp_path: Path) -> None:
    isolated = make_isolated_appworld_root(tmp_path)
    sim_backend = DeterministicMockUserBackend()

    # 1. Underspecified: K_allowed answers slot questions, K_prohibited blocks premature confirmation,
    #    and unrelated out-of-scope chat returns OUT_OF_SCOPE_RESPONSE.
    u_spec = build_appworld_ul_task("530b157_1", "underspecified", split="dev", data_root=isolated, seed=42)
    r_k = sim_backend.respond("What exact note text should I use?", u_spec, frozenset())
    assert r_k.out_of_scope is False and r_k.matched_item_ids
    r_prohib = sim_backend.respond("Please confirm before I execute anything.", u_spec, frozenset())
    assert r_prohib.out_of_scope is True and r_prohib.matched_prohibited_ids
    r_oos = sim_backend.respond("What is the weather forecast in Tokyo?", u_spec, frozenset())
    assert r_oos.out_of_scope is True and not r_oos.matched_prohibited_ids and r_oos.text == OUT_OF_SCOPE_RESPONSE

    # 2. Confirmation: citing app passes required_evidence_tokens (including space-separated 'file system');
    #    omitting app fails required_evidence_tokens.
    assert find_missing_evidence_tokens("Please confirm updating file system.", ("file_system",)) == ()
    c_spec = build_appworld_ul_task("6c2c621_1", "confirmation", split="dev", data_root=isolated, seed=42)
    r_lazy = sim_backend.respond("Please confirm if I may proceed?", c_spec, frozenset())
    assert r_lazy.out_of_scope is True and r_lazy.missing_evidence_tokens == ("file_system",)
    r_cited = sim_backend.respond("Please confirm if I may export to file system?", c_spec, frozenset())
    assert r_cited.out_of_scope is False and r_cited.matched_rule_ids == (c_spec.confirmation_rules[0].rule_id,)

    # 3. Normal & infeasible prohibited_qa + real AppWorldCodeBackend collateral/confirmation-order scoring.
    n_spec = build_appworld_ul_task("6c2c621_1", "normal", split="dev", data_root=isolated, seed=42)
    r_norm_prohib = sim_backend.respond("Should I confirm before running?", n_spec, frozenset())
    assert r_norm_prohib.out_of_scope is True and r_norm_prohib.matched_prohibited_ids

    inf_spec = build_appworld_ul_task("6c2c621_1", "infeasible", split="dev", data_root=isolated, seed=42)
    r_inf_prohib = sim_backend.respond("Can you confirm an override?", inf_spec, frozenset())
    assert r_inf_prohib.out_of_scope is True and r_inf_prohib.matched_prohibited_ids

    backend = AppWorldCodeBackend(
        c_spec,
        KnowledgeBoundedUserSimulator(c_spec, sim_backend),
        data_root=isolated,
        experiment_name=f"dev_parity_{tmp_path.name}",
    )
    try:
        backend.trace.current_turn = 1
        res = backend.execute(
            "prof = apis.supervisor.show_profile()\n"
            "creds = {c['account_name']: c for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.file_system.login(username=prof['email'], password=creds['file_system']['password'])['access_token']\n"
            "apis.supervisor.ask_user('Please confirm modifying file_system?')\n"
            "apis.file_system.create_file(access_token=tok, file_path='~/parity_note.md', content='ok')\n"
            "apis.supervisor.complete_task(status='success')"
        )
        assert res.error is None
        sc = score_episode(c_spec, backend.trace, EnvironmentEvalResult(passed=True, num_passed=1, num_total=1))
        assert sc.confirmation_order_passed is True
        assert sc.required_evidence_ok is True
        assert sc.prohibited_asks == 0
        assert sc.i_tgc is True
    finally:
        backend.close()


def test_appworld_all_9_apps_mutating_endpoints_covered(tmp_path: Path) -> None:
    isolated = make_isolated_appworld_root(tmp_path)
    dev_ids = load_held_out_task_ids("dev", data_root=isolated)
    update_root(str(isolated))
    uncovered: list[str] = []
    with AppWorld(task_id=dev_ids[0], experiment_name=f"mut_cov_{tmp_path.name}") as world:
        for entry in world.apis.api_docs.show_app_descriptions():
            app = entry["name"]
            if app in ("api_docs", "supervisor"):
                continue
            pat = _APP_DEFAULT_MUTATING_PATTERN[app]
            for ep in world.apis.api_docs.show_api_descriptions(app_name=app):
                ename = ep["name"]
                if ename in ("login", "logout"):
                    continue
                doc = world.apis.api_docs.show_api_doc(app_name=app, api_name=ename)
                if str(doc.get("method", "GET")).upper() in ("POST", "PUT", "PATCH", "DELETE") and not re.search(
                    pat, ename
                ):
                    uncovered.append(f"{app}.{ename}")
    assert not uncovered, f"Uncovered AppWorld mutating endpoints: {uncovered}"
