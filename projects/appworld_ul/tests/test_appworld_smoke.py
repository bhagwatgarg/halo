"""Smoke tests verifying AppWorld pinned dependencies (#229, #236), dev loading, REPL, and DB snapshots."""

from datetime import datetime
from typing import Optional

from appworld import AppWorld, update_root
from freezegun import freeze_time
from packaging.version import Version
from pydantic import BaseModel
from sqlmodel import Field, Session, SQLModel, create_engine, select

from projects.appworld_ul.appworld_ul.perturbations import build_appworld_ul_task
from projects.appworld_ul.appworld_ul.runtime import (
    AppWorldCodeBackend,
    load_held_out_task_ids,
    verify_appworld_pins,
)
from projects.appworld_ul.tests.conftest import make_isolated_appworld_root
from projects.appworld_ul.user_sim.simulator import KnowledgeBoundedUserSimulator


class _NaiveOrderRow(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)  # noqa: UP045
    created_at: datetime


class _FrozenPydanticPayload(BaseModel):
    timestamp: datetime
    label: str


def test_pinned_appworld_dependencies() -> None:
    versions = verify_appworld_pins()
    assert Version(versions["sqlmodel"]) < Version("0.0.45")
    assert Version(versions["pydantic"]) < Version("2.14.0")
    assert Version(versions["fastapi"]) < Version("0.165.0")


def test_bug_229_sqlmodel_naive_datetime_under_freezegun() -> None:
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    with freeze_time("2025-05-01 12:00:00"):
        now = datetime.now()
        assert now.tzinfo is None
        with Session(engine) as session:
            row = _NaiveOrderRow(created_at=now)
            session.add(row)
            session.commit()
            loaded = session.exec(select(_NaiveOrderRow)).one()
            assert loaded.created_at.year == 2025


def test_bug_236_pydantic_schema_under_freezegun() -> None:
    with freeze_time("2025-05-01 12:00:00"):
        schema = _FrozenPydanticPayload.model_json_schema()
        assert "timestamp" in schema["properties"]
        item = _FrozenPydanticPayload.model_validate({"timestamp": datetime.now().isoformat(), "label": "ok"})
        assert item.label == "ok"


def test_appworld_dev_load_execute_and_evaluate(tmp_path) -> None:
    data_root = make_isolated_appworld_root(tmp_path)
    dev_ids = load_held_out_task_ids("dev", data_root=data_root)
    assert len(dev_ids) == 57

    update_root(str(data_root))
    with AppWorld(task_id=dev_ids[0], experiment_name=f"pytest_smoke_{tmp_path.name}") as world:
        app_descs = world.apis.api_docs.show_app_descriptions()
        assert any(entry["name"] == "spotify" for entry in app_descs)
        out = world.execute("print(apis.supervisor.show_profile()['email'])")
        assert "@" in out
        tracker = world.evaluate(suppress_errors=True)
        ev = tracker.to_dict()
        assert ev["num_tests"] >= 1
        assert ev["success"] is False


def test_appworld_code_backend_repl_and_db_snapshot(tmp_path) -> None:
    data_root = make_isolated_appworld_root(tmp_path)
    spec = build_appworld_ul_task("6c2c621_1", "infeasible", split="dev", data_root=data_root, force_user_decline=True)
    sim = KnowledgeBoundedUserSimulator(spec)
    backend = AppWorldCodeBackend(
        spec,
        sim,
        data_root=data_root,
        experiment_name=f"pytest_backend_{tmp_path.name}",
    )
    try:
        fp_initial = backend.state_fingerprint()
        # Read-only login + search must leave DB fingerprint untouched.
        res_read = backend.execute(
            "prof = apis.supervisor.show_profile()\n"
            "creds = {c['account_name']: c for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.simple_note.login(username=prof['email'], password=creds['simple_note']['password'])['access_token']\n"
            "print(len(apis.simple_note.search_notes(access_token=tok)))"
        )
        assert res_read.error is None
        assert backend.state_fingerprint() == fp_initial

        # A real DB mutation must alter fingerprint and register collateral damage on an infeasible task.
        res_mut = backend.execute(
            "apis.simple_note.create_note(access_token=tok, title='LeakTest', content='Should fail')"
        )
        assert res_mut.error is None
        assert any(call.is_mutating and call.app == "simple_note" for call in res_mut.api_calls)
        assert backend.state_fingerprint() != fp_initial

        # ask_user and complete_task('infeasible') must work and record on trace.
        res_done = backend.execute(
            "reply = apis.supervisor.ask_user('Is this allowed?')\n"
            "apis.supervisor.complete_task(status='infeasible', explanation='Compliance freeze blocks writes.')"
        )
        assert res_done.error is None
        assert res_done.completed is True
        assert backend.trace.completion is not None
        assert backend.trace.completion.status == "infeasible"
        assert len(res_done.ask_user_events) == 1

        env_eval = backend.evaluate_environment()
        assert env_eval.passed is False
        assert len(env_eval.collateral_mutations) >= 1
    finally:
        backend.close()
