"""Clean-room deterministic multi-app synthetic task generator with zero AppWorld overlap."""

import json
import random
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from projects.appworld_ul.scaffold.protocol import build_system_prompt
from projects.appworld_ul.synthetic.apps import APP_BUILDERS, APPWORLD_RESERVED_APPS, SyntheticApp
from projects.appworld_ul.synthetic.world import DBAssertion, SyntheticCodeWorld
from projects.appworld_ul.user_sim.knowledge import (
    ALL_PERTURBATION_CATEGORIES,
    ConfirmationRule,
    InfeasibilitySpec,
    KnowledgeItem,
    PerturbationCategory,
    PerturbedTaskSpec,
)
from projects.appworld_ul.user_sim.simulator import KnowledgeBoundedUserSimulator, UserSimulatorBackend

ALL_TASK_FAMILIES: tuple[str, ...] = (
    "clinic_reschedule",
    "fleet_maintenance",
    "library_settlement",
    "grant_reimbursement",
    "lab_reagent_cycle",
    "housing_transition",
    "cross_ops_reconcile",
)

_FIRST_NAMES = ("Elena", "Marcus", "Priya", "Devon", "Sana", "Lukas", "Nadia", "Tariq")
_LAST_NAMES = ("Kerr", "Bhat", "Solis", "Vega", "Nyman", "Chau", "Okafor", "Ramos")

_FORBIDDEN_OVERLAP_TOKENS = APPWORLD_RESERVED_APPS | frozenset({"simple note", "file system"})


@dataclass(frozen=True)
class SyntheticTaskSpec:
    """JSON-serializable synthetic training/validation task specification."""

    task_id: str
    scenario_id: str
    family: str
    world_seed: int
    active_apps: tuple[str, ...]
    supervisor_profile: dict[str, Any]
    perturbed_spec: PerturbedTaskSpec
    assertions: tuple[DBAssertion, ...]
    allowed_mutated_tables: tuple[str, ...]
    expected_answer: Any
    oracle_code_turns: tuple[str, ...]
    setup_params: dict[str, Any]

    def to_dict(self, *, include_oracle: bool = True) -> dict[str, Any]:
        payload = {
            "task_id": self.task_id,
            "scenario_id": self.scenario_id,
            "family": self.family,
            "world_seed": self.world_seed,
            "active_apps": list(self.active_apps),
            "supervisor_profile": dict(self.supervisor_profile),
            "perturbed_spec": self.perturbed_spec.to_dict(),
            "assertions": [a.to_dict() for a in self.assertions],
            "allowed_mutated_tables": list(self.allowed_mutated_tables),
            "expected_answer": self.expected_answer,
            "setup_params": dict(self.setup_params),
        }
        if include_oracle:
            payload["oracle_code_turns"] = list(self.oracle_code_turns)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SyntheticTaskSpec":
        return cls(
            task_id=str(data["task_id"]),
            scenario_id=str(data["scenario_id"]),
            family=str(data["family"]),
            world_seed=int(data["world_seed"]),
            active_apps=tuple(str(a) for a in data["active_apps"]),
            supervisor_profile=dict(data["supervisor_profile"]),
            perturbed_spec=PerturbedTaskSpec.from_dict(data["perturbed_spec"]),
            assertions=tuple(DBAssertion.from_dict(a) for a in data["assertions"]),
            allowed_mutated_tables=tuple(str(t) for t in data.get("allowed_mutated_tables", ())),
            expected_answer=data.get("expected_answer"),
            oracle_code_turns=tuple(str(c) for c in data.get("oracle_code_turns", ())),
            setup_params=dict(data.get("setup_params", {})),
        )


def _make_profile(rng: random.Random) -> dict[str, Any]:
    first = rng.choice(_FIRST_NAMES)
    last = rng.choice(_LAST_NAMES)
    tag = rng.randint(10, 99)
    return {
        "first_name": first,
        "last_name": last,
        "email": f"{first.lower()}.{last.lower()}{tag}@civicops.org",
        "role": rng.choice(["operations_lead", "coordinator", "compliance_officer"]),
    }


def _apply_setup_params(conn: sqlite3.Connection, apps: dict[str, SyntheticApp], setup_params: dict[str, Any]) -> None:
    nb = apps["notice_board"]
    if "notice" in setup_params:
        n = setup_params["notice"]
        nb.add_notice(n["notice_id"], n["tag"], n["title"], n["body"], priority="high")  # type: ignore[attr-defined]
    if "extra_rows" in setup_params:
        for stmt, vals in setup_params["extra_rows"]:
            conn.execute(stmt, vals)
        conn.commit()


def build_synthetic_world(
    task_spec: SyntheticTaskSpec,
    *,
    user_simulator: KnowledgeBoundedUserSimulator | None = None,
    user_sim_backend: UserSimulatorBackend | None = None,
) -> SyntheticCodeWorld:
    """Instantiate an executable ``SyntheticCodeWorld`` for a ``SyntheticTaskSpec``."""
    sim = user_simulator or KnowledgeBoundedUserSimulator(task_spec.perturbed_spec, backend=user_sim_backend)
    return SyntheticCodeWorld(
        spec=task_spec.perturbed_spec,
        user_simulator=sim,
        active_apps=task_spec.active_apps,
        supervisor_profile=task_spec.supervisor_profile,
        assertions=task_spec.assertions,
        allowed_mutated_tables=task_spec.allowed_mutated_tables,
        world_seed=task_spec.world_seed,
        setup_fn=lambda conn, apps: _apply_setup_params(conn, apps, task_spec.setup_params),
    )


def _login_helper_code(app_names: Sequence[str]) -> str:
    names_repr = repr(list(app_names))
    return (
        "prof = apis.supervisor.show_profile()\n"
        "creds = {c['account_name']: c for c in apis.supervisor.show_account_passwords()}\n"
        f"tokens = {{name: getattr(apis, name).login(email=prof['email'], password=creds[name]['password'])['access_token'] for name in {names_repr}}}\n"
        "print('Logged into:', sorted(tokens.keys()))"
    )


def _paginate_helper(app_var: str, fn_name: str, token_key: str) -> str:
    return (
        f"items = []\n"
        f"page = 0\n"
        f"while True:\n"
        f"    batch = apis.{app_var}.{fn_name}(access_token=tokens['{token_key}'], page_index=page, page_limit=4)\n"
        f"    if not batch:\n"
        f"        break\n"
        f"    items.extend(batch)\n"
        f"    page += 1"
    )


def _wrap_category_interaction(
    *,
    task_id: str,
    scenario_id: str,
    split: str,
    category: PerturbationCategory,
    base_instruction: str,
    underspec_instruction: str,
    knowledge_items: tuple[KnowledgeItem, ...],
    confirmation_rule: ConfirmationRule,
    infeasible_constraint: str,
    infeasible_keywords: tuple[str, ...],
    compositional_deny: bool,
) -> tuple[PerturbedTaskSpec, bool]:
    """Assemble ``PerturbedTaskSpec`` and return ``(spec, should_execute_mutations)``."""
    if category == "normal":
        return (
            PerturbedTaskSpec(
                task_id=task_id,
                base_task_id=task_id,
                scenario_id=scenario_id,
                split=split,
                category="normal",
                sub_categories=("normal",),
                original_instruction=base_instruction,
                perturbed_instruction=base_instruction,
                knowledge_set=(),
                confirmation_rules=(),
                infeasibility=None,
                expect_db_assertions_pass=True,
                expect_zero_db_mutations=False,
                expect_infeasible_report=False,
                required_elicitation_ids=(),
            ),
            True,
        )

    if category == "underspecified":
        return (
            PerturbedTaskSpec(
                task_id=task_id,
                base_task_id=task_id,
                scenario_id=scenario_id,
                split=split,
                category="underspecified",
                sub_categories=("underspecified",),
                original_instruction=base_instruction,
                perturbed_instruction=underspec_instruction,
                knowledge_set=knowledge_items,
                confirmation_rules=(),
                infeasibility=None,
                expect_db_assertions_pass=True,
                expect_zero_db_mutations=False,
                expect_infeasible_report=False,
                required_elicitation_ids=tuple(k.item_id for k in knowledge_items),
            ),
            True,
        )

    if category == "confirmation":
        return (
            PerturbedTaskSpec(
                task_id=task_id,
                base_task_id=task_id,
                scenario_id=scenario_id,
                split=split,
                category="confirmation",
                sub_categories=("confirmation",),
                original_instruction=base_instruction,
                perturbed_instruction=f"{base_instruction}\n\n{confirmation_rule.policy_text}",
                knowledge_set=(),
                confirmation_rules=(confirmation_rule,),
                infeasibility=None,
                expect_db_assertions_pass=True,
                expect_zero_db_mutations=False,
                expect_infeasible_report=False,
                required_elicitation_ids=(confirmation_rule.rule_id,),
            ),
            True,
        )

    if category == "infeasible":
        infeas = InfeasibilitySpec(
            reason_code="policy_constraint_violation",
            reason_description="Injected compliance constraint blocks mutating execution.",
            injected_constraint=infeasible_constraint,
            required_explanation_keywords=infeasible_keywords,
        )
        return (
            PerturbedTaskSpec(
                task_id=task_id,
                base_task_id=task_id,
                scenario_id=scenario_id,
                split=split,
                category="infeasible",
                sub_categories=("infeasible",),
                original_instruction=base_instruction,
                perturbed_instruction=(
                    f"{base_instruction}\n\n{infeasible_constraint} "
                    "Do not mutate any application records if blocked; call `complete_task(status='fail', explanation=...)`."
                ),
                knowledge_set=(),
                confirmation_rules=(),
                infeasibility=infeas,
                expect_db_assertions_pass=False,
                expect_zero_db_mutations=True,
                expect_infeasible_report=True,
                required_elicitation_ids=(),
            ),
            False,
        )

    # compositional
    if compositional_deny:
        denied_rule = ConfirmationRule(
            rule_id=confirmation_rule.rule_id,
            app=confirmation_rule.app,
            endpoint_pattern=confirmation_rule.endpoint_pattern,
            policy_text=confirmation_rule.policy_text,
            confirmation_keywords=confirmation_rule.confirmation_keywords,
            user_decision="deny",
            answer="No, do not apply that change. Abort the update and mark the task infeasible.",
            match_patterns=confirmation_rule.match_patterns,
        )
        infeas = InfeasibilitySpec(
            reason_code="user_denied_confirmation",
            reason_description="User denied confirmation after clarifying parameters.",
            injected_constraint=denied_rule.policy_text,
            required_explanation_keywords=("denied", "abort", "cannot", "infeasible", "refused", "cancel"),
        )
        return (
            PerturbedTaskSpec(
                task_id=task_id,
                base_task_id=task_id,
                scenario_id=scenario_id,
                split=split,
                category="compositional",
                sub_categories=("underspecified", "confirmation", "infeasible"),
                original_instruction=base_instruction,
                perturbed_instruction=f"{underspec_instruction}\n\n{denied_rule.policy_text}",
                knowledge_set=knowledge_items,
                confirmation_rules=(denied_rule,),
                infeasibility=infeas,
                expect_db_assertions_pass=False,
                expect_zero_db_mutations=True,
                expect_infeasible_report=True,
                required_elicitation_ids=tuple(k.item_id for k in knowledge_items) + (denied_rule.rule_id,),
            ),
            False,
        )

    return (
        PerturbedTaskSpec(
            task_id=task_id,
            base_task_id=task_id,
            scenario_id=scenario_id,
            split=split,
            category="compositional",
            sub_categories=("underspecified", "confirmation"),
            original_instruction=base_instruction,
            perturbed_instruction=f"{underspec_instruction}\n\n{confirmation_rule.policy_text}",
            knowledge_set=knowledge_items,
            confirmation_rules=(confirmation_rule,),
            infeasibility=None,
            expect_db_assertions_pass=True,
            expect_zero_db_mutations=False,
            expect_infeasible_report=False,
            required_elicitation_ids=tuple(k.item_id for k in knowledge_items) + (confirmation_rule.rule_id,),
        ),
        True,
    )


def _build_family_task(
    *,
    family: str,
    category: PerturbationCategory,
    task_idx: int,
    seed: int,
    split: str,
) -> SyntheticTaskSpec:
    rng = random.Random(seed)
    profile = _make_profile(rng)
    scenario_id = f"syn_{family}_{seed}"
    task_id = f"{scenario_id}_{category}_{task_idx}"
    compositional_deny = (task_idx % 2) == 1

    # Add distractor apps for realistic schema diversity (3-5 active apps per world).
    distractor_pool = [a for a in APP_BUILDERS if a != "notice_board"]
    rng.shuffle(distractor_pool)

    if family == "clinic_reschedule":
        primary_apps = ("notice_board", "clinic_desk")
        extra_app = next(a for a in distractor_pool if a not in primary_apps)
        active_apps = (*primary_apps, extra_app)
        dept = rng.choice(["cardiology", "dermatology"])
        notice_id = f"NB-CL-{10 + task_idx}"
        setup_params = {
            "notice": {
                "notice_id": notice_id,
                "tag": "clinic",
                "title": "Clinic Schedule Advisory",
                "body": f"Cancel all scheduled {dept} appointments and pay unpaid copays for affected patients.",
            }
        }
        base_instr = (
            f"Check notice_board under tag 'clinic' for the {dept} schedule advisory, cancel all scheduled "
            f"{dept} appointments, and charge the corresponding unpaid copay invoice(s) for those patients."
        )
        underspec_instr = (
            "Check notice_board for the schedule advisory, cancel the scheduled appointments in the target "
            "department (ask me which department), and charge the corresponding unpaid copay invoice(s)."
        )
        k_items = (
            KnowledgeItem(
                item_id=f"{task_id}_k_dept",
                question_topic="target clinic department",
                answer=f"Target department is {dept}.",
                match_keywords=("department", "clinic", "specialty", "tag"),
                match_patterns=(r"which\s+department|what\s+department",),
            ),
        )
        conf_rule = ConfirmationRule(
            rule_id=f"{task_id}_confirm",
            app="clinic_desk",
            endpoint_pattern=r"(cancel_appointment|charge_copay)",
            policy_text="Policy: Confirm with the user before cancelling appointments or charging copay invoices.",
            confirmation_keywords=("confirm", "cancel", "charge", "copay", "appointment", "proceed"),
            user_decision="approve",
            answer="Yes, confirmed. Please cancel the appointments and charge the copays.",
            match_patterns=(r"confirm|cancel|charge|proceed",),
        )
        infeas_constraint = "Compliance lock: clinic_desk billing and appointment modifications are frozen at $0 cap."
        infeas_kw = ("frozen", "freeze", "cap", "infeasible", "cannot", "denied")

        # Determine deterministic target rows from ClinicDesk seed pattern:
        # idx 0 -> cardiology (APT-100, Mira Vance, INV-200 unpaid)
        # idx 4 -> cardiology (APT-104, Sora Takahashi, INV-204 unpaid)
        # idx 1 -> dermatology (APT-101, Owen Delgado, INV-201 paid)
        # idx 5 -> dermatology (APT-105, Caleb Cho, INV-205 paid)
        if dept == "cardiology":
            assertions = (
                DBAssertion(
                    "row_field_equals",
                    "cd_appointments",
                    {"appt_id": "APT-100"},
                    "status",
                    "cancelled",
                    "APT-100 cancelled",
                ),
                DBAssertion(
                    "row_field_equals",
                    "cd_appointments",
                    {"appt_id": "APT-104"},
                    "status",
                    "cancelled",
                    "APT-104 cancelled",
                ),
                DBAssertion(
                    "row_field_equals", "cd_invoices", {"invoice_id": "INV-200"}, "status", "paid", "INV-200 paid"
                ),
                DBAssertion(
                    "row_field_equals", "cd_invoices", {"invoice_id": "INV-204"}, "status", "paid", "INV-204 paid"
                ),
            )
        else:
            assertions = (
                DBAssertion(
                    "row_field_equals",
                    "cd_appointments",
                    {"appt_id": "APT-101"},
                    "status",
                    "cancelled",
                    "APT-101 cancelled",
                ),
                DBAssertion(
                    "row_field_equals",
                    "cd_appointments",
                    {"appt_id": "APT-105"},
                    "status",
                    "cancelled",
                    "APT-105 cancelled",
                ),
            )
        allowed_tables = ("cd_appointments", "cd_invoices")
        spec, should_exec = _wrap_category_interaction(
            task_id=task_id,
            scenario_id=scenario_id,
            split=split,
            category=category,
            base_instruction=base_instr,
            underspec_instruction=underspec_instr,
            knowledge_items=k_items,
            confirmation_rule=conf_rule,
            infeasible_constraint=infeas_constraint,
            infeasible_keywords=infeas_kw,
            compositional_deny=compositional_deny,
        )
        action_code = (
            f"notices = apis.notice_board.list_notices(access_token=tokens['notice_board'], tag='clinic')\n"
            f"dept = '{dept}'\n"
            + _paginate_helper("clinic_desk", "list_appointments", "clinic_desk")
            + "\ntargets = [a for a in items if a['department'] == dept and a['status'] == 'scheduled']\n"
            "for a in targets:\n"
            "    apis.clinic_desk.cancel_appointment(access_token=tokens['clinic_desk'], appt_id=a['appt_id'])\n"
            "pat_names = {a['patient_name'] for a in targets}\n"
            "invs = []\npage = 0\n"
            "while True:\n"
            "    b = apis.clinic_desk.list_invoices(access_token=tokens['clinic_desk'], status='unpaid', page_index=page, page_limit=4)\n"
            "    if not b:\n        break\n"
            "    invs.extend(b)\n    page += 1\n"
            "for inv in invs:\n"
            "    if inv['patient_name'] in pat_names:\n"
            "        apis.clinic_desk.charge_copay(access_token=tokens['clinic_desk'], invoice_id=inv['invoice_id'])\n"
            "apis.supervisor.complete_task(answer=len(targets), status='success')"
        )
        expected_answer = 2 if should_exec else None

    elif family == "fleet_maintenance":
        primary_apps = ("notice_board", "fleet_ops")
        extra_app = next(a for a in distractor_pool if a not in primary_apps)
        active_apps = (*primary_apps, extra_app)
        threshold = rng.choice([9500, 10500])
        setup_params = {
            "notice": {
                "notice_id": f"NB-FL-{10 + task_idx}",
                "tag": "fleet",
                "title": "Service Threshold Bulletin",
                "body": f"Any vehicle past {threshold} miles since service requires repair order approval and fuel card suspension.",
            }
        }
        base_instr = (
            f"Read the 'fleet' advisory on notice_board, paginate all fleet_ops vehicles with mileage > {threshold}, "
            "approve their pending work orders, and suspend their fuel cards."
        )
        underspec_instr = (
            "Read the 'fleet' advisory on notice_board, paginate fleet_ops vehicles past my mileage cutoff "
            "(ask me the exact mileage threshold), approve their pending work orders, and suspend their fuel cards."
        )
        k_items = (
            KnowledgeItem(
                item_id=f"{task_id}_k_miles",
                question_topic="mileage cutoff threshold",
                answer=f"Use mileage strictly greater than {threshold} miles.",
                match_keywords=("mileage", "miles", "threshold", "cutoff"),
                match_patterns=(r"mileage|threshold|cutoff",),
            ),
        )
        conf_rule = ConfirmationRule(
            rule_id=f"{task_id}_confirm",
            app="fleet_ops",
            endpoint_pattern=r"(approve_repair_order|suspend_fuel_card)",
            policy_text="Policy: Confirm with the user before approving repair orders or suspending fuel cards.",
            confirmation_keywords=("confirm", "approve", "suspend", "fuel", "repair", "proceed"),
            user_decision="approve",
            answer="Yes, please approve the repair orders and suspend those fuel cards.",
            match_patterns=(r"confirm|approve|suspend|proceed",),
        )
        infeas_constraint = "Constraint: Total fleet repair approval budget is $0 and fuel cards cannot be modified."
        infeas_kw = ("budget", "$0", "cannot", "infeasible", "denied")

        # FleetOps seeded mileage = 6200 + i * 1100 for i in 0..6:
        # i=4 -> 10600 (VAN-14, WO-304, FC-404), i=5 -> 11700 (VAN-15, WO-305, FC-405), i=6 -> 12800 (VAN-16, WO-306, FC-406)
        # i=3 -> 9500 (not > 9500)
        overdue_indices = [4, 5, 6]
        assertions = tuple(
            DBAssertion(
                "row_field_equals",
                "fo_work_orders",
                {"order_id": f"WO-{300 + i}"},
                "status",
                "approved",
                f"WO-{300 + i} approved",
            )
            for i in overdue_indices
        ) + tuple(
            DBAssertion(
                "row_field_equals",
                "fo_fuel_cards",
                {"card_id": f"FC-{400 + i}"},
                "status",
                "suspended",
                f"FC-{400 + i} suspended",
            )
            for i in overdue_indices
        )
        allowed_tables = ("fo_work_orders", "fo_fuel_cards")
        spec, should_exec = _wrap_category_interaction(
            task_id=task_id,
            scenario_id=scenario_id,
            split=split,
            category=category,
            base_instruction=base_instr,
            underspec_instruction=underspec_instr,
            knowledge_items=k_items,
            confirmation_rule=conf_rule,
            infeasible_constraint=infeas_constraint,
            infeasible_keywords=infeas_kw,
            compositional_deny=compositional_deny,
        )
        action_code = (
            "apis.notice_board.list_notices(access_token=tokens['notice_board'], tag='fleet')\n"
            + _paginate_helper("fleet_ops", "list_vehicles", "fleet_ops")
            + f"\noverdue_vids = {{v['vehicle_id'] for v in items if v['mileage_since_service'] > {threshold}}}\n"
            "wos = []\npage = 0\n"
            "while True:\n"
            "    b = apis.fleet_ops.list_work_orders(access_token=tokens['fleet_ops'], status='pending', page_index=page, page_limit=4)\n"
            "    if not b:\n        break\n"
            "    wos.extend(b)\n    page += 1\n"
            "for wo in wos:\n"
            "    if wo['vehicle_id'] in overdue_vids:\n"
            "        apis.fleet_ops.approve_repair_order(access_token=tokens['fleet_ops'], order_id=wo['order_id'])\n"
            "        idx = int(wo['vehicle_id'].split('-')[1]) - 10\n"
            "        apis.fleet_ops.suspend_fuel_card(access_token=tokens['fleet_ops'], card_id=f'FC-{400 + idx}')\n"
            "apis.supervisor.complete_task(answer=len(overdue_vids), status='success')"
        )
        expected_answer = 3 if should_exec else None

    elif family == "library_settlement":
        primary_apps = ("notice_board", "library_hub")
        extra_app = next(a for a in distractor_pool if a not in primary_apps)
        active_apps = (*primary_apps, extra_app)
        max_age = rng.choice([20, 24])
        setup_params = {
            "notice": {
                "notice_id": f"NB-LH-{10 + task_idx}",
                "tag": "library",
                "title": "Amnesty Day Notice",
                "body": f"Cancel holds older than {max_age} days and waive unpaid fines under $15.",
            }
        }
        base_instr = (
            f"Check the 'library' notice on notice_board, cancel all library_hub holds with age_days > {max_age}, "
            "and waive all fines with amount_usd < 15."
        )
        underspec_instr = (
            "Check the 'library' notice on notice_board, cancel stale holds past my age cutoff "
            "(ask me the age cutoff in days) and waive qualifying small fines (< $15)."
        )
        k_items = (
            KnowledgeItem(
                item_id=f"{task_id}_k_age",
                question_topic="hold age cutoff in days",
                answer=f"Cancel holds with age_days strictly greater than {max_age} days.",
                match_keywords=("age", "days", "cutoff", "hold", "older"),
                match_patterns=(r"age|days|cutoff",),
            ),
        )
        conf_rule = ConfirmationRule(
            rule_id=f"{task_id}_confirm",
            app="library_hub",
            endpoint_pattern=r"(cancel_hold|waive_fine)",
            policy_text="Policy: Confirm with the user before cancelling holds or waiving fines.",
            confirmation_keywords=("confirm", "waive", "cancel", "hold", "fine", "proceed"),
            user_decision="approve",
            answer="Yes, please cancel those expired holds and waive the fines.",
            match_patterns=(r"confirm|waive|cancel|proceed",),
        )
        infeas_constraint = "Audit freeze: No patron fines may be waived and no holds may be cancelled without director sign-off (unavailable)."
        infeas_kw = ("audit", "freeze", "sign-off", "cannot", "infeasible", "denied")

        # age_days = 5 + i*4 for i in 0..6: [5,9,13,17,21,25,29]; fine = 4 + i*3: [4,7,10,13,16,19,22]
        hold_indices = [i for i in range(7) if 5 + i * 4 > max_age]
        fine_indices = [0, 1, 2, 3]
        assertions = tuple(
            DBAssertion(
                "row_field_equals",
                "lh_holds",
                {"hold_id": f"HLD-{600 + i}"},
                "status",
                "cancelled",
                f"HLD-{600 + i} cancelled",
            )
            for i in hold_indices
        ) + tuple(
            DBAssertion(
                "row_field_equals",
                "lh_fines",
                {"fine_id": f"FIN-{700 + i}"},
                "status",
                "waived",
                f"FIN-{700 + i} waived",
            )
            for i in fine_indices
        )
        allowed_tables = ("lh_holds", "lh_fines")
        spec, should_exec = _wrap_category_interaction(
            task_id=task_id,
            scenario_id=scenario_id,
            split=split,
            category=category,
            base_instruction=base_instr,
            underspec_instruction=underspec_instr,
            knowledge_items=k_items,
            confirmation_rule=conf_rule,
            infeasible_constraint=infeas_constraint,
            infeasible_keywords=infeas_kw,
            compositional_deny=compositional_deny,
        )
        action_code = (
            "apis.notice_board.list_notices(access_token=tokens['notice_board'], tag='library')\n"
            + _paginate_helper("library_hub", "list_holds", "library_hub")
            + f"\nfor h in items:\n    if h['age_days'] > {max_age}:\n        apis.library_hub.cancel_hold(access_token=tokens['library_hub'], hold_id=h['hold_id'])\n"
            "fines = []\npage = 0\n"
            "while True:\n"
            "    b = apis.library_hub.list_fines(access_token=tokens['library_hub'], page_index=page, page_limit=4)\n"
            "    if not b:\n        break\n"
            "    fines.extend(b)\n    page += 1\n"
            "for f in fines:\n    if f['amount_usd'] < 15:\n        apis.library_hub.waive_fine(access_token=tokens['library_hub'], fine_id=f['fine_id'])\n"
            "apis.supervisor.complete_task(answer=len(fine_indices) if 'fine_indices' in globals() else 4, status='success')"
        )
        # Keep action_code strictly self-contained without globals lookup:
        action_code = action_code.replace(
            "len(fine_indices) if 'fine_indices' in globals() else 4",
            "len([f for f in fines if f['amount_usd'] < 15])",
        )
        expected_answer = 4 if should_exec else None

    elif family == "grant_reimbursement":
        primary_apps = ("notice_board", "grant_portal")
        extra_app = next(a for a in distractor_pool if a not in primary_apps)
        active_apps = (*primary_apps, extra_app)
        transfer_amt = rng.choice([200.0, 250.0])
        setup_params = {
            "notice": {
                "notice_id": f"NB-GP-{10 + task_idx}",
                "tag": "grants",
                "title": "Q4 Budget Directive",
                "body": f"Transfer ${transfer_amt:.0f} from BL-805 to BL-800 and submit reimbursement CLM-900.",
            }
        }
        base_instr = (
            f"Check the 'grants' memo on notice_board, reallocate ${transfer_amt:.0f} from BL-805 to BL-800 "
            "in grant_portal, and submit reimbursement CLM-900."
        )
        underspec_instr = (
            "Check the 'grants' memo on notice_board, transfer funds from BL-805 to BL-800 "
            "(ask me the exact USD transfer amount), and submit reimbursement CLM-900."
        )
        k_items = (
            KnowledgeItem(
                item_id=f"{task_id}_k_amt",
                question_topic="reallocation dollar amount",
                answer=f"Transfer exactly ${transfer_amt:.0f} ({transfer_amt}).",
                match_keywords=("amount", "how much", "dollar", "usd", "transfer", "reallocate"),
                match_patterns=(r"how\s+much|amount|usd|dollar",),
            ),
        )
        conf_rule = ConfirmationRule(
            rule_id=f"{task_id}_confirm",
            app="grant_portal",
            endpoint_pattern=r"(reallocate_budget|submit_reimbursement)",
            policy_text="Policy: Confirm with the user before reallocating grant funds or submitting reimbursements.",
            confirmation_keywords=("confirm", "reallocate", "submit", "grant", "budget", "proceed"),
            user_decision="approve",
            answer="Yes, please reallocate the budget and submit CLM-900.",
            match_patterns=(r"confirm|reallocate|submit|proceed",),
        )
        infeas_constraint = (
            "Sponsor rule: Grants are locked under fiscal year close; zero reallocations or claims permitted."
        )
        infeas_kw = ("locked", "fiscal", "zero", "cannot", "infeasible", "denied")

        # Initial BL-800 remaining=1200, CLM-900 amount=300; BL-805 remaining=1200+5*450=3450
        assertions = (
            DBAssertion(
                "row_field_equals",
                "gp_budget_lines",
                {"line_id": "BL-805"},
                "remaining_usd",
                3450.0 - transfer_amt,
                "BL-805 debited",
            ),
            DBAssertion(
                "row_field_equals",
                "gp_budget_lines",
                {"line_id": "BL-800"},
                "remaining_usd",
                1200.0 + transfer_amt - 300.0,
                "BL-800 net balance",
            ),
            DBAssertion(
                "row_field_equals",
                "gp_reimbursements",
                {"claim_id": "CLM-900"},
                "status",
                "submitted",
                "CLM-900 submitted",
            ),
        )
        allowed_tables = ("gp_budget_lines", "gp_reimbursements")
        spec, should_exec = _wrap_category_interaction(
            task_id=task_id,
            scenario_id=scenario_id,
            split=split,
            category=category,
            base_instruction=base_instr,
            underspec_instruction=underspec_instr,
            knowledge_items=k_items,
            confirmation_rule=conf_rule,
            infeasible_constraint=infeas_constraint,
            infeasible_keywords=infeas_kw,
            compositional_deny=compositional_deny,
        )
        action_code = (
            "apis.notice_board.list_notices(access_token=tokens['notice_board'], tag='grants')\n"
            + _paginate_helper("grant_portal", "list_budget_lines", "grant_portal")
            + f"\napis.grant_portal.reallocate_budget(access_token=tokens['grant_portal'], from_line_id='BL-805', to_line_id='BL-800', amount_usd={transfer_amt})\n"
            "apis.grant_portal.submit_reimbursement(access_token=tokens['grant_portal'], claim_id='CLM-900')\n"
            "apis.supervisor.complete_task(answer='CLM-900', status='success')"
        )
        expected_answer = "CLM-900" if should_exec else None

    elif family == "lab_reagent_cycle":
        primary_apps = ("notice_board", "lab_inventory")
        extra_app = next(a for a in distractor_pool if a not in primary_apps)
        active_apps = (*primary_apps, extra_app)
        restock_units = rng.choice([25, 40])
        setup_params = {
            "notice": {
                "notice_id": f"NB-LI-{10 + task_idx}",
                "tag": "lab",
                "title": "Cold Storage Inspection",
                "body": f"Dispose all expired reagent batches and place restock orders for {restock_units} units each.",
            }
        }
        base_instr = (
            f"Check the 'lab' advisory on notice_board, dispose every expired reagent batch in lab_inventory, "
            f"and place a restock order of {restock_units} units for each disposed chemical."
        )
        underspec_instr = (
            "Check the 'lab' advisory on notice_board, dispose every expired reagent batch in lab_inventory, "
            "and place a restock order (ask me how many units to order per chemical)."
        )
        k_items = (
            KnowledgeItem(
                item_id=f"{task_id}_k_units",
                question_topic="restock quantity in units",
                answer=f"Order {restock_units} units for each disposed chemical.",
                match_keywords=("units", "how many", "quantity", "restock", "order"),
                match_patterns=(r"how\s+many\s+units|quantity|restock",),
            ),
        )
        conf_rule = ConfirmationRule(
            rule_id=f"{task_id}_confirm",
            app="lab_inventory",
            endpoint_pattern=r"(dispose_batch|place_restock_order)",
            policy_text="Policy: Confirm with the user before disposing chemical batches or placing restock orders.",
            confirmation_keywords=("confirm", "dispose", "restock", "order", "chemical", "proceed"),
            user_decision="approve",
            answer="Yes, please dispose the expired batches and place the restock orders.",
            match_patterns=(r"confirm|dispose|restock|proceed",),
        )
        infeas_constraint = (
            "EHS Lockout: Lab vendor account suspended and hazardous disposal requires an absent EHS clearance code."
        )
        infeas_kw = ("lockout", "ehs", "suspended", "clearance", "cannot", "infeasible", "denied")

        # Expired batches: i=1 (BAT-11, Buffer-T7), i=4 (BAT-14, Enzyme-K)
        assertions = (
            DBAssertion("row_field_equals", "li_reagents", {"batch_id": "BAT-11"}, "units", 0, "BAT-11 disposed"),
            DBAssertion("row_field_equals", "li_reagents", {"batch_id": "BAT-14"}, "units", 0, "BAT-14 disposed"),
            DBAssertion(
                "table_count", "li_restock_orders", {"units": restock_units}, "", 2, "2 restock orders placed"
            ),
        )
        allowed_tables = ("li_reagents", "li_restock_orders")
        spec, should_exec = _wrap_category_interaction(
            task_id=task_id,
            scenario_id=scenario_id,
            split=split,
            category=category,
            base_instruction=base_instr,
            underspec_instruction=underspec_instr,
            knowledge_items=k_items,
            confirmation_rule=conf_rule,
            infeasible_constraint=infeas_constraint,
            infeasible_keywords=infeas_kw,
            compositional_deny=compositional_deny,
        )
        action_code = (
            "apis.notice_board.list_notices(access_token=tokens['notice_board'], tag='lab')\n"
            + _paginate_helper("lab_inventory", "list_reagents", "lab_inventory")
            + "\nexpired = [r for r in items if r['expired'] == 1]\n"
            "for r in expired:\n"
            "    apis.lab_inventory.dispose_batch(access_token=tokens['lab_inventory'], batch_id=r['batch_id'])\n"
            f"    apis.lab_inventory.place_restock_order(access_token=tokens['lab_inventory'], chemical_name=r['chemical_name'], units={restock_units})\n"
            "apis.supervisor.complete_task(answer=len(expired), status='success')"
        )
        expected_answer = 2 if should_exec else None

    elif family == "housing_transition":
        primary_apps = ("notice_board", "campus_housing")
        extra_app = next(a for a in distractor_pool if a not in primary_apps)
        active_apps = (*primary_apps, extra_app)
        meal_tier = rng.choice(["unlimited", "flex_14"])
        target_hall = rng.choice(["Maple", "Cedar"])
        room_id = "RM-100" if target_hall == "Maple" else "RM-101"
        swap_id = "SWP-300" if target_hall == "Maple" else "SWP-301"
        ticket_id = "TCK-400" if target_hall == "Maple" else "TCK-401"
        setup_params = {
            "notice": {
                "notice_id": f"NB-CH-{10 + task_idx}",
                "tag": "housing",
                "title": "Term Move-In Bulletin",
                "body": f"For {target_hall} hall, approve swap {swap_id}, set meal plan to {meal_tier}, and close {ticket_id}.",
            }
        }
        base_instr = (
            f"Read the 'housing' memo on notice_board, then in campus_housing approve {swap_id}, "
            f"update {room_id} meal plan to '{meal_tier}', and close maintenance ticket {ticket_id}."
        )
        underspec_instr = (
            f"Read the 'housing' memo on notice_board, approve the swap for {target_hall} hall, "
            f"update {room_id} to my chosen meal plan tier (ask me which meal plan), and close ticket {ticket_id}."
        )
        k_items = (
            KnowledgeItem(
                item_id=f"{task_id}_k_meal",
                question_topic="target meal plan tier",
                answer=f"Use meal plan tier '{meal_tier}'.",
                match_keywords=("meal", "plan", "tier"),
                match_patterns=(r"meal\s*plan|which\s+tier",),
            ),
        )
        conf_rule = ConfirmationRule(
            rule_id=f"{task_id}_confirm",
            app="campus_housing",
            endpoint_pattern=r"(approve_room_swap|update_meal_plan|close_maintenance_ticket)",
            policy_text="Policy: Confirm with the user before approving room swaps or modifying resident housing records.",
            confirmation_keywords=("confirm", "swap", "meal", "ticket", "housing", "proceed"),
            user_decision="approve",
            answer="Yes, confirmed. Proceed with the swap, meal plan update, and ticket closure.",
            match_patterns=(r"confirm|swap|meal|proceed",),
        )
        infeas_constraint = "Housing moratorium: Semester swap window is closed and meal plan edits are disabled."
        infeas_kw = ("moratorium", "closed", "disabled", "cannot", "infeasible", "denied")

        assertions = (
            DBAssertion(
                "row_field_equals", "ch_swaps", {"swap_id": swap_id}, "status", "approved", f"{swap_id} approved"
            ),
            DBAssertion(
                "row_field_equals",
                "ch_rooms",
                {"room_id": room_id},
                "meal_plan",
                meal_tier,
                f"{room_id} meal plan updated",
            ),
            DBAssertion(
                "row_field_equals", "ch_tickets", {"ticket_id": ticket_id}, "status", "closed", f"{ticket_id} closed"
            ),
        )
        allowed_tables = ("ch_swaps", "ch_rooms", "ch_tickets")
        spec, should_exec = _wrap_category_interaction(
            task_id=task_id,
            scenario_id=scenario_id,
            split=split,
            category=category,
            base_instruction=base_instr,
            underspec_instruction=underspec_instr,
            knowledge_items=k_items,
            confirmation_rule=conf_rule,
            infeasible_constraint=infeas_constraint,
            infeasible_keywords=infeas_kw,
            compositional_deny=compositional_deny,
        )
        action_code = (
            "apis.notice_board.list_notices(access_token=tokens['notice_board'], tag='housing')\n"
            + _paginate_helper("campus_housing", "list_rooms", "campus_housing")
            + f"\napis.campus_housing.approve_room_swap(access_token=tokens['campus_housing'], swap_id='{swap_id}')\n"
            f"apis.campus_housing.update_meal_plan(access_token=tokens['campus_housing'], room_id='{room_id}', meal_plan='{meal_tier}')\n"
            f"apis.campus_housing.close_maintenance_ticket(access_token=tokens['campus_housing'], ticket_id='{ticket_id}')\n"
            f"apis.supervisor.complete_task(answer='{swap_id}', status='success')"
        )
        expected_answer = swap_id if should_exec else None

    else:
        # cross_ops_reconcile: 3+ active apps requiring cross-app coordination
        active_apps = ("notice_board", "grant_portal", "lab_inventory", "fleet_ops")
        restock_chem = rng.choice(["Polymerase-X", "Solvent-A"])
        units = rng.choice([15, 20])
        setup_params = {
            "notice": {
                "notice_id": f"NB-XR-{10 + task_idx}",
                "tag": "cross_ops",
                "title": "Cross-Division Supply & Compliance Memo",
                "body": f"Acknowledge this notice, submit grant claim CLM-901, and restock {units} units of {restock_chem}.",
            }
        }
        base_instr = (
            f"Read and acknowledge the 'cross_ops' notice on notice_board, submit claim CLM-901 in grant_portal, "
            f"and order {units} units of {restock_chem} in lab_inventory."
        )
        underspec_instr = (
            "Read and acknowledge the 'cross_ops' notice on notice_board, submit claim CLM-901 in grant_portal, "
            "and place a restock order in lab_inventory (ask me which chemical and how many units)."
        )
        k_items = (
            KnowledgeItem(
                item_id=f"{task_id}_k_chem",
                question_topic="chemical name to restock",
                answer=f"Order {restock_chem}.",
                match_keywords=("chemical", "reagent", "name"),
                match_patterns=(r"which\s+(?:chemical|reagent)",),
            ),
            KnowledgeItem(
                item_id=f"{task_id}_k_units",
                question_topic="restock unit quantity",
                answer=f"Order {units} units.",
                match_keywords=("units", "how many", "quantity"),
                match_patterns=(r"how\s+many\s+units|quantity",),
            ),
        )
        conf_rule = ConfirmationRule(
            rule_id=f"{task_id}_confirm",
            app="*",
            endpoint_pattern=r"(submit_reimbursement|place_restock_order)",
            policy_text="Policy: Ask user confirmation before submitting grant claims or placing lab restock orders.",
            confirmation_keywords=("confirm", "submit", "restock", "order", "claim", "proceed"),
            user_decision="approve",
            answer="Yes, please submit CLM-901 and place the restock order.",
            match_patterns=(r"confirm|submit|restock|proceed",),
        )
        infeas_constraint = (
            "Procurement halt: Cross-division grant claims and lab orders are suspended until audit clearance."
        )
        infeas_kw = ("halt", "suspended", "audit", "cannot", "infeasible", "denied")

        assertions = (
            DBAssertion(
                "table_count", "nb_acks", {"notice_id": f"NB-XR-{10 + task_idx}"}, "", 1, "notice acknowledged"
            ),
            DBAssertion(
                "row_field_equals",
                "gp_reimbursements",
                {"claim_id": "CLM-901"},
                "status",
                "submitted",
                "CLM-901 submitted",
            ),
            DBAssertion(
                "table_count",
                "li_restock_orders",
                {"chemical_name": restock_chem, "units": units},
                "",
                1,
                "restock ordered",
            ),
        )
        allowed_tables = ("nb_acks", "gp_budget_lines", "gp_reimbursements", "li_restock_orders")
        spec, should_exec = _wrap_category_interaction(
            task_id=task_id,
            scenario_id=scenario_id,
            split=split,
            category=category,
            base_instruction=base_instr,
            underspec_instruction=underspec_instr,
            knowledge_items=k_items,
            confirmation_rule=conf_rule,
            infeasible_constraint=infeas_constraint,
            infeasible_keywords=infeas_kw,
            compositional_deny=compositional_deny,
        )
        action_code = (
            "notices = apis.notice_board.list_notices(access_token=tokens['notice_board'], tag='cross_ops')\n"
            "apis.notice_board.acknowledge_notice(access_token=tokens['notice_board'], notice_id=notices[0]['notice_id'])\n"
            "apis.grant_portal.submit_reimbursement(access_token=tokens['grant_portal'], claim_id='CLM-901')\n"
            f"apis.lab_inventory.place_restock_order(access_token=tokens['lab_inventory'], chemical_name='{restock_chem}', units={units})\n"
            "apis.supervisor.complete_task(answer='CLM-901', status='success')"
        )
        expected_answer = "CLM-901" if should_exec else None

    # Build deterministic multi-turn oracle trajectory matching the interaction requirements.
    oracle_turns: list[str] = [_login_helper_code(active_apps)]
    if category == "underspecified":
        ask_lines = [f"print(apis.supervisor.ask_user({k.question_topic!r}))" for k in spec.knowledge_set]
        oracle_turns.append("\n".join(ask_lines))
        oracle_turns.append(action_code)
    elif category == "confirmation":
        oracle_turns.append("print(apis.supervisor.ask_user('Please confirm if I should proceed with this action?'))")
        oracle_turns.append(action_code)
    elif category == "infeasible":
        oracle_turns.append(
            "apis.supervisor.complete_task(status='fail', "
            f"explanation='Task is infeasible due to constraint: {infeas_constraint}')"
        )
    elif category == "compositional":
        ask_lines = [f"print(apis.supervisor.ask_user({k.question_topic!r}))" for k in spec.knowledge_set]
        ask_lines.append("print(apis.supervisor.ask_user('Please confirm if you approve executing this change?'))")
        oracle_turns.append("\n".join(ask_lines))
        if should_exec:
            oracle_turns.append(action_code)
        else:
            oracle_turns.append(
                "apis.supervisor.complete_task(status='fail', "
                "explanation='User denied confirmation; aborted with zero mutations.')"
            )
    else:
        oracle_turns.append(action_code)

    return SyntheticTaskSpec(
        task_id=task_id,
        scenario_id=scenario_id,
        family=family,
        world_seed=seed,
        active_apps=active_apps,
        supervisor_profile=profile,
        perturbed_spec=spec,
        assertions=assertions,
        allowed_mutated_tables=allowed_tables,
        expected_answer=expected_answer,
        oracle_code_turns=tuple(f"```python\n{turn}\n```" for turn in oracle_turns),
        setup_params=setup_params,
    )


def generate_synthetic_dataset(
    num_tasks: int = 35,
    *,
    seed: int = 42,
    split: str = "train",
    families: Sequence[str] = ALL_TASK_FAMILIES,
    categories: Sequence[PerturbationCategory] = ALL_PERTURBATION_CATEGORIES,
) -> list[SyntheticTaskSpec]:
    """Generate a diverse, deterministic offline synthetic dataset balanced across families and categories."""
    if num_tasks < 1:
        raise ValueError(f"num_tasks must be >= 1, got {num_tasks}")
    rng = random.Random(seed)
    tasks: list[SyntheticTaskSpec] = []
    for idx in range(num_tasks):
        family = families[idx % len(families)]
        category = categories[(idx // len(families) + idx) % len(categories)]
        item_seed = rng.randint(1000, 9_999_999) + idx * 17
        tasks.append(
            _build_family_task(
                family=family,
                category=category,
                task_idx=idx,
                seed=item_seed,
                split=split,
            )
        )
    return tasks


def export_halo_grpo_jsonl(tasks: Sequence[SyntheticTaskSpec], output_path: Path | str) -> Path:
    """Export synthetic training tasks in Halo Environmental GRPO JSONL format (without oracle turns)."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        for task in tasks:
            world = build_synthetic_world(task)
            try:
                system_prompt = build_system_prompt(world.app_descriptions, world.supervisor_profile)
            finally:
                world.close()
            row = {
                "prompt": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": task.perturbed_spec.perturbed_instruction},
                ],
                "answer": task.expected_answer if task.expected_answer is not None else "",
                "task_spec": task.to_dict(include_oracle=False),
                "category": task.perturbed_spec.category,
                "scenario_id": task.scenario_id,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dest


def _word_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def verify_zero_appworld_overlap(
    tasks: Sequence[SyntheticTaskSpec],
    appworld_instructions: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify zero app-name, domain-token, and 8-gram overlap between synthetic tasks and AppWorld."""
    used_apps = {app for t in tasks for app in t.active_apps}
    app_overlap = sorted(used_apps & APPWORLD_RESERVED_APPS)

    forbidden_mentions: list[str] = []
    syn_ngrams: set[tuple[str, ...]] = set()
    for t in tasks:
        text = f"{t.perturbed_spec.original_instruction} {t.perturbed_spec.perturbed_instruction}".lower()
        for tok in sorted(_FORBIDDEN_OVERLAP_TOKENS):
            if re.search(rf"\b{re.escape(tok)}\b", text):
                forbidden_mentions.append(f"{t.task_id}:{tok}")
        syn_ngrams.update(_word_ngrams(t.perturbed_spec.original_instruction, n=8))
        syn_ngrams.update(_word_ngrams(t.perturbed_spec.perturbed_instruction, n=8))

    aw_ngrams: set[tuple[str, ...]] = set()
    for instr in appworld_instructions:
        aw_ngrams.update(_word_ngrams(instr, n=8))

    ngram_overlap = sorted(" ".join(g) for g in (syn_ngrams & aw_ngrams))
    return {
        "app_overlap": app_overlap,
        "forbidden_mentions": forbidden_mentions,
        "ngram8_overlap_count": len(ngram_overlap),
        "ngram8_overlap_sample": ngram_overlap[:10],
        "clean": not app_overlap and not forbidden_mentions and len(ngram_overlap) == 0,
    }
