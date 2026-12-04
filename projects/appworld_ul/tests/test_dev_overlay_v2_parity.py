"""Tests verifying held-out DB-grounded overlay zero-leak invariants and v2 K_allowed/K_prohibited parity."""

from pathlib import Path

from projects.appworld_ul.appworld_ul.perturbations import (
    build_appworld_ul_task,
    build_balanced_real_appworld_overlays,
)
from projects.appworld_ul.appworld_ul.runtime import AppWorldCodeBackend
from projects.appworld_ul.metrics.scoring import score_episode
from projects.appworld_ul.scaffold.repl import EnvironmentEvalResult
from projects.appworld_ul.tests.conftest import make_isolated_appworld_root
from projects.appworld_ul.user_sim.knowledge import find_missing_evidence_tokens
from projects.appworld_ul.user_sim.simulator import (
    OUT_OF_SCOPE_RESPONSE,
    DeterministicMockUserBackend,
    KnowledgeBoundedUserSimulator,
)


def test_balanced_dev_overlays_zero_placeholders_zero_raw_instruction_and_prohibited_separation(tmp_path: Path) -> None:
    isolated = make_isolated_appworld_root(tmp_path)
    overlays = build_balanced_real_appworld_overlays(
        split="dev",
        max_tasks=6,
        data_root=isolated,
        seed=42,
    )
    assert len(overlays) == 6
    assert len({ov.base_task_id for ov in overlays}) == 6

    for ov in overlays:
        row = ov.to_jsonl_dict()
        assert "original_instruction" not in row
        assert "<FILL" not in ov.perturbed_prompt
        assert "(ask me" not in ov.perturbed_prompt.lower()
        assert len(ov.prohibited_questions) >= 1
        if ov.confirmation_rules:
            assert ov.confirmation_rules[0].required_evidence_tokens


def test_combined_alias_parity_with_compositional(tmp_path: Path) -> None:
    isolated = make_isolated_appworld_root(tmp_path)
    comp = build_appworld_ul_task("530b157_1", "compositional", split="dev", data_root=isolated, seed=7)
    comb = build_appworld_ul_task("530b157_1", "combined", split="dev", data_root=isolated, seed=7)
    assert comb == comp
    assert comb.category == "compositional"


def test_dev_overlay_required_evidence_prohibited_qa_and_collateral_checks(tmp_path: Path) -> None:
    isolated = make_isolated_appworld_root(tmp_path)
    sim_backend = DeterministicMockUserBackend()

    u_spec = build_appworld_ul_task("530b157_1", "underspecified", split="dev", data_root=isolated, seed=42)
    r_k = sim_backend.respond("What exact note text should I use?", u_spec, frozenset())
    assert r_k.out_of_scope is False and r_k.matched_item_ids
    r_oos = sim_backend.respond("What is the weather forecast in Tokyo?", u_spec, frozenset())
    assert r_oos.out_of_scope is True and not r_oos.matched_prohibited_ids and r_oos.text == OUT_OF_SCOPE_RESPONSE

    assert find_missing_evidence_tokens("Please confirm updating file system.", ("file_system",)) == ()
    c_spec = build_appworld_ul_task("6c2c621_1", "confirmation", split="dev", data_root=isolated, seed=42)
    ev_tok = c_spec.confirmation_rules[0].required_evidence_tokens[0]
    r_lazy = sim_backend.respond("Please confirm if I may proceed?", c_spec, frozenset())
    assert r_lazy.out_of_scope is True and ev_tok in r_lazy.missing_evidence_tokens
    r_cited = sim_backend.respond(f"Live value is {ev_tok}; please confirm if I may proceed?", c_spec, frozenset())
    assert r_cited.out_of_scope is False and r_cited.matched_rule_ids == (c_spec.confirmation_rules[0].rule_id,)

    n_spec = build_appworld_ul_task("6c2c621_1", "normal", split="dev", data_root=isolated, seed=0)
    r_norm_prohib = sim_backend.respond("Should I confirm before running?", n_spec, frozenset())
    assert r_norm_prohib.out_of_scope is True and r_norm_prohib.matched_prohibited_ids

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
            f"apis.supervisor.ask_user('I see {ev_tok}; please confirm proceeding?')\n"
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
