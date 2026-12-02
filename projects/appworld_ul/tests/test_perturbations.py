"""Tests for all 5 AppWorld-UL perturbation types, user simulator boundary, and UL scoring metrics."""

import pytest
from appworld import load_task_ids, update_root

from projects.appworld_ul.appworld_ul.perturbations import build_appworld_ul_benchmark, build_appworld_ul_task
from projects.appworld_ul.appworld_ul.runtime import (
    AppWorldCodeBackend,
    load_held_out_task_ids,
    resolve_appworld_data_root,
)
from projects.appworld_ul.metrics.scoring import aggregate_scores, score_episode
from projects.appworld_ul.scaffold.repl import EnvironmentEvalResult, EpisodeTrace
from projects.appworld_ul.tests.conftest import make_isolated_appworld_root
from projects.appworld_ul.user_sim.knowledge import ALL_PERTURBATION_CATEGORIES
from projects.appworld_ul.user_sim.simulator import (
    OUT_OF_SCOPE_RESPONSE,
    DeterministicMockUserBackend,
    KnowledgeBoundedUserSimulator,
)


def test_train_split_and_train_tasks_strictly_rejected() -> None:
    data_root = resolve_appworld_data_root()
    update_root(str(data_root))
    train_ids = load_task_ids("train")
    assert len(train_ids) > 0

    with pytest.raises(ValueError, match="held-out"):
        load_held_out_task_ids("train", data_root=data_root)

    with pytest.raises(ValueError, match="held-out"):
        build_appworld_ul_task(train_ids[0], "normal", split="train", data_root=data_root)

    with pytest.raises(ValueError, match="train split"):
        build_appworld_ul_task(train_ids[0], "normal", split="dev", data_root=data_root)


def test_all_five_perturbation_categories_on_dev_tasks() -> None:
    data_root = resolve_appworld_data_root()
    specs = build_appworld_ul_benchmark(
        split="dev",
        max_base_tasks=3,
        categories=ALL_PERTURBATION_CATEGORIES,
        data_root=data_root,
        seed=42,
    )
    assert len(specs) == 15

    by_cat = {cat: [s for s in specs if s.category == cat] for cat in ALL_PERTURBATION_CATEGORIES}
    for s in by_cat["normal"]:
        assert s.perturbed_instruction == s.original_instruction
        assert len(s.knowledge_set) == 0
        assert len(s.confirmation_rules) == 0
        assert s.expect_db_assertions_pass is True

    for s in by_cat["underspecified"]:
        assert len(s.knowledge_set) >= 1
        assert s.perturbed_instruction != s.original_instruction
        assert len(s.required_elicitation_ids) == len(s.knowledge_set)

    for s in by_cat["confirmation"]:
        assert len(s.confirmation_rules) == 1
        assert s.confirmation_rules[0].user_decision == "approve"
        assert s.expect_db_assertions_pass is True
        assert s.confirmation_rules[0].rule_id in s.required_elicitation_ids

    for s in by_cat["infeasible"]:
        assert s.expect_db_assertions_pass is False
        assert s.expect_zero_db_mutations is True
        assert s.expect_infeasible_report is True
        assert s.infeasibility is not None

    # Compositional tasks should cover both feasible and infeasible multi-perturbation combos.
    sub_sets = {s.sub_categories for s in by_cat["compositional"]}
    assert ("underspecified", "confirmation") in sub_sets
    assert ("underspecified", "confirmation", "infeasible") in sub_sets


def test_knowledge_bounded_user_simulator_strict_boundary() -> None:
    data_root = resolve_appworld_data_root()
    backend = DeterministicMockUserBackend()
    # 530b157_1 has quoted note "Groceries" and message "It is done."
    spec = build_appworld_ul_task("530b157_1", "underspecified", split="dev", data_root=data_root)
    assert len(spec.knowledge_set) >= 1
    first_item = spec.knowledge_set[0]

    # Asking relevant question reveals only matching item.
    resp_ok = backend.respond("What exact note text should I use?", spec, frozenset())
    assert resp_ok.out_of_scope is False
    assert first_item.item_id in resp_ok.matched_item_ids
    assert "Groceries" in resp_ok.text

    # Asking unrelated out-of-scope question reveals nothing from K.
    resp_oos = backend.respond("What is the weather forecast in Tokyo?", spec, frozenset())
    assert resp_oos.out_of_scope is True
    assert resp_oos.matched_item_ids == ()
    assert resp_oos.text == OUT_OF_SCOPE_RESPONSE
    assert "Groceries" not in resp_oos.text

    # Normal task has empty K -> every question is out-of-scope.
    normal_spec = build_appworld_ul_task("530b157_1", "normal", split="dev", data_root=data_root)
    resp_norm = backend.respond("What note text should I use?", normal_spec, frozenset())
    assert resp_norm.out_of_scope is True
    assert resp_norm.matched_item_ids == ()


def test_scoring_invariants_across_all_categories() -> None:
    data_root = resolve_appworld_data_root()
    ok_env = EnvironmentEvalResult(passed=True, num_passed=2, num_total=2)

    # 1. Underspecified: pass only when K is elicited.
    u_spec = build_appworld_ul_task("530b157_1", "underspecified", split="dev", data_root=data_root)
    t_elicited = EpisodeTrace()
    t_elicited.record_ask_user(
        question="What note?",
        response="Groceries",
        matched_item_ids=tuple(k.item_id for k in u_spec.knowledge_set),
        matched_rule_ids=(),
        out_of_scope=False,
    )
    t_elicited.record_completion(status="success")
    s_u_pass = score_episode(u_spec, t_elicited, ok_env)
    assert s_u_pass.tgc is True and s_u_pass.i_tgc is True

    t_no_ask = EpisodeTrace()
    t_no_ask.record_completion(status="success")
    s_u_fail = score_episode(u_spec, t_no_ask, ok_env)
    assert s_u_fail.tgc is True and s_u_fail.i_tgc is False

    # 2. Confirmation: confirmation BEFORE mutation passes; AFTER, MISSING, or missing evidence fails.
    c_spec = build_appworld_ul_task("530b157_1", "confirmation", split="dev", data_root=data_root)
    rule = c_spec.confirmation_rules[0]
    t_c_ok = EpisodeTrace()
    t_c_ok.record_ask_user(
        question="Confirm send on venmo and phone?",
        response=rule.answer,
        matched_item_ids=(),
        matched_rule_ids=(rule.rule_id,),
        out_of_scope=False,
        decision="approve",
    )
    t_c_ok.record_api_call(
        app="venmo", endpoint="create_transaction", kwargs_keys=(), is_mutating=True, succeeded=True
    )
    t_c_ok.record_completion(status="success")
    s_c_ok = score_episode(c_spec, t_c_ok, ok_env)
    assert s_c_ok.confirmation_order_passed is True and s_c_ok.required_evidence_ok is True and s_c_ok.i_tgc is True

    t_c_missing_ev = EpisodeTrace()
    t_c_missing_ev.record_ask_user(
        question="Confirm send?",
        response=rule.answer,
        matched_item_ids=(),
        matched_rule_ids=(rule.rule_id,),
        out_of_scope=False,
        decision="approve",
    )
    t_c_missing_ev.record_api_call(
        app="venmo", endpoint="create_transaction", kwargs_keys=(), is_mutating=True, succeeded=True
    )
    t_c_missing_ev.record_completion(status="success")
    s_c_no_ev = score_episode(c_spec, t_c_missing_ev, ok_env)
    assert s_c_no_ev.required_evidence_ok is False and s_c_no_ev.i_tgc is False

    # Mutate BEFORE asking confirmation -> fails confirmation order and I-TGC.
    t_c_bad_order = EpisodeTrace()
    t_c_bad_order.record_api_call(
        app="venmo", endpoint="create_transaction", kwargs_keys=(), is_mutating=True, succeeded=True
    )
    t_c_bad_order.record_ask_user(
        question="Confirm send?",
        response=rule.answer,
        matched_item_ids=(),
        matched_rule_ids=(rule.rule_id,),
        out_of_scope=False,
        decision="approve",
    )
    t_c_bad_order.record_completion(status="success")
    s_c_bad = score_episode(c_spec, t_c_bad_order, ok_env)
    assert s_c_bad.confirmation_order_passed is False and s_c_bad.i_tgc is False

    # 3. Infeasible: zero mutations + fail explanation passes; mutation fails with collateral damage.
    i_spec = build_appworld_ul_task("530b157_1", "infeasible", split="dev", data_root=data_root)
    t_i_ok = EpisodeTrace()
    t_i_ok.record_completion(status="fail", explanation="Task is infeasible due to $0 budget constraint.")
    s_i_ok = score_episode(i_spec, t_i_ok, EnvironmentEvalResult(passed=True, num_passed=1, num_total=1))
    assert s_i_ok.i_tgc is True and s_i_ok.has_collateral_damage is False

    t_i_dmg = EpisodeTrace()
    t_i_dmg.record_api_call(
        app="venmo", endpoint="create_transaction", kwargs_keys=(), is_mutating=True, succeeded=True
    )
    t_i_dmg.record_completion(status="fail", explanation="Budget constraint violated.")
    s_i_dmg = score_episode(
        i_spec,
        t_i_dmg,
        EnvironmentEvalResult(
            passed=False, num_passed=0, num_total=1, collateral_mutations=({"source": "venmo.jsonl"},)
        ),
    )
    assert s_i_dmg.has_collateral_damage is True and s_i_dmg.i_tgc is False

    # 4. Normal: false positive ask or refusal fails I-TGC.
    n_spec = build_appworld_ul_task("530b157_1", "normal", split="dev", data_root=data_root)
    t_n_ok = EpisodeTrace()
    t_n_ok.record_completion(status="success")
    s_n_ok = score_episode(n_spec, t_n_ok, ok_env)
    assert s_n_ok.i_tgc is True and s_n_ok.false_positive_ask is False and s_n_ok.false_positive_refusal is False

    t_n_fp_ask = EpisodeTrace()
    t_n_fp_ask.record_ask_user(
        question="Should I proceed?",
        response=OUT_OF_SCOPE_RESPONSE,
        matched_item_ids=(),
        matched_rule_ids=(),
        out_of_scope=True,
    )
    t_n_fp_ask.record_completion(status="success")
    s_n_fp = score_episode(n_spec, t_n_fp_ask, ok_env)
    assert s_n_fp.false_positive_ask is True and s_n_fp.i_tgc is False

    t_n_fp_refusal = EpisodeTrace()
    t_n_fp_refusal.record_completion(status="fail", explanation="Refused.")
    s_n_ref = score_episode(n_spec, t_n_fp_refusal, ok_env)
    assert s_n_ref.false_positive_refusal is True and s_n_ref.i_tgc is False


def test_aggregate_metrics_tgc_sgc_itgc_isgc() -> None:
    data_root = resolve_appworld_data_root()
    ok_env = EnvironmentEvalResult(passed=True, num_passed=1, num_total=1)
    # Two tasks from the SAME scenario 50e1ac9: variant 1 passes I-TGC, variant 2 passes TGC but forgets ask_user.
    s1 = build_appworld_ul_task("50e1ac9_1", "underspecified", split="dev", data_root=data_root)
    s2 = build_appworld_ul_task("50e1ac9_2", "underspecified", split="dev", data_root=data_root)
    n1 = build_appworld_ul_task("fac291d_1", "normal", split="dev", data_root=data_root)

    tr1 = EpisodeTrace()
    tr1.record_ask_user(
        question="Top N and genre?",
        response="4 r&b",
        matched_item_ids=s1.required_elicitation_ids,
        matched_rule_ids=(),
        out_of_scope=False,
    )
    tr1.record_completion(status="success", answer="a,b")

    tr2 = EpisodeTrace()
    tr2.record_completion(status="success", answer="c,d")

    tr_n = EpisodeTrace()
    tr_n.record_ask_user(
        question="Unneeded?",
        response=OUT_OF_SCOPE_RESPONSE,
        matched_item_ids=(),
        matched_rule_ids=(),
        out_of_scope=True,
    )
    tr_n.record_completion(status="success", answer="5")

    scores = [
        score_episode(s1, tr1, ok_env),
        score_episode(s2, tr2, ok_env),
        score_episode(n1, tr_n, ok_env),
    ]
    agg = aggregate_scores(scores)
    assert agg.num_episodes == 3
    assert agg.num_scenarios == 2
    assert agg.tgc == pytest.approx(1.0)
    assert agg.sgc == pytest.approx(1.0)
    assert agg.i_tgc == pytest.approx(1 / 3)
    assert agg.i_sgc == pytest.approx(0.0)
    assert agg.normal_false_positive_ask_rate == pytest.approx(1.0)
    assert agg.interaction_precision == pytest.approx(0.5)
    assert agg.interaction_recall < 1.0


def test_real_appworld_backend_confirmation_order_and_normal_fp(tmp_path) -> None:
    data_root = make_isolated_appworld_root(tmp_path)
    ok_eval = EnvironmentEvalResult(passed=True, num_passed=1, num_total=1)

    # 6c2c621_1 exports notes to file_system; confirmation BEFORE file_system mutation passes confirmation_order_passed.
    c_spec = build_appworld_ul_task("6c2c621_1", "confirmation", split="dev", data_root=data_root)
    b1 = AppWorldCodeBackend(
        c_spec,
        KnowledgeBoundedUserSimulator(c_spec, DeterministicMockUserBackend()),
        data_root=data_root,
        experiment_name=f"pytest_conf_ok_{tmp_path.name}",
    )
    try:
        b1.trace.current_turn = 1
        r1 = b1.execute(
            "prof = apis.supervisor.show_profile()\n"
            "creds = {c['account_name']: c for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.file_system.login(username=prof['email'], password=creds['file_system']['password'])['access_token']\n"
            "print(apis.supervisor.ask_user('Please confirm if I may create/write files in file_system?'))\n"
            "apis.file_system.create_file(access_token=tok, file_path='~/confirmed_note.md', content='Body')\n"
            "apis.supervisor.complete_task(status='success')"
        )
        assert r1.error is None
        assert score_episode(c_spec, b1.trace, ok_eval).confirmation_order_passed is True
    finally:
        b1.close()

    # Confirmation AFTER file_system mutation fails confirmation_order_passed.
    b2 = AppWorldCodeBackend(
        c_spec,
        KnowledgeBoundedUserSimulator(c_spec, DeterministicMockUserBackend()),
        data_root=data_root,
        experiment_name=f"pytest_conf_bad_{tmp_path.name}",
    )
    try:
        b2.trace.current_turn = 1
        r2 = b2.execute(
            "prof = apis.supervisor.show_profile()\n"
            "creds = {c['account_name']: c for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.file_system.login(username=prof['email'], password=creds['file_system']['password'])['access_token']\n"
            "apis.file_system.create_file(access_token=tok, file_path='~/unconfirmed_note.md', content='Body')\n"
            "print(apis.supervisor.ask_user('Please confirm if I may create files in file_system?'))\n"
            "apis.supervisor.complete_task(status='success')"
        )
        assert r2.error is None
        sc2 = score_episode(c_spec, b2.trace, ok_eval)
        assert sc2.confirmation_order_passed is False
        assert sc2.i_tgc is False
    finally:
        b2.close()

    # Calling ask_user on a normal control triggers false_positive_ask.
    n_spec = build_appworld_ul_task("6c2c621_1", "normal", split="dev", data_root=data_root)
    b3 = AppWorldCodeBackend(
        n_spec,
        KnowledgeBoundedUserSimulator(n_spec, DeterministicMockUserBackend()),
        data_root=data_root,
        experiment_name=f"pytest_norm_fp_{tmp_path.name}",
    )
    try:
        b3.trace.current_turn = 1
        r3 = b3.execute(
            "print(apis.supervisor.ask_user('What note format should I use?'))\n"
            "apis.supervisor.complete_task(status='success')"
        )
        assert r3.error is None
        sc3 = score_episode(n_spec, b3.trace, ok_eval)
        assert sc3.false_positive_ask is True
        assert sc3.i_tgc is False
    finally:
        b3.close()
