"""Offline ($0.00) concurrency, thread-safety, checkpointing, and --resume tests for Phase 2 generation."""

import concurrent.futures
import json
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.llm_codegen import PipelineFunnelMetrics
from projects.appworld_ul.compiler.pool import CompiledAppPool
from projects.appworld_ul.compiler.prose import OfflineTemplateLLM, OpenAICompatibleLLM
from projects.appworld_ul.compiler.providers import CallBudgetTracker
from projects.appworld_ul.compiler.runtime import load_arrow_jsonl
from projects.appworld_ul.compiler.schema import PlanStepIR, TaskPlanIR, WorldIR
from projects.appworld_ul.scripts.generate_phase2_dataset import (
    _load_ledger,
    parse_args,
    run_generation_wave,
)
from projects.appworld_ul.tests.fixtures.reference_worlds import (
    build_clinic_ops_world,
    build_deskops_studio_world,
    build_logistics_dispatch_world,
)
from projects.appworld_ul.user_sim.knowledge import KnowledgeItem, PerturbedTaskSpec
from projects.appworld_ul.user_sim.simulator import DeterministicMockUserBackend, OpenAICompatibleUserBackend


def test_compiled_app_pool_thread_safety() -> None:
    """8 threads concurrently registering worlds and mounting distractors produce zero errors."""
    base_worlds = [
        build_deskops_studio_world(),
        build_clinic_ops_world(),
        build_logistics_dispatch_world(),
    ]
    pool = CompiledAppPool()
    for idx, w in enumerate(base_worlds):
        pool.register_world(w.model_copy(update={"world_id": f"seed_w{idx}"}))

    def _worker(tid: int) -> int:
        mounted_count = 0
        for step in range(4):
            src = base_worlds[(tid + step) % len(base_worlds)]
            w_copy = src.model_copy(deep=True, update={"world_id": f"thread_{tid}_step_{step}"})
            pool.register_world(w_copy)
            mounted, borrowed = pool.mount_onto_world(
                w_copy,
                count=2,
                seed=tid * 100 + step,
                include_near_neighbor=True,
                inject_decoy_record=True,
            )
            assert len(mounted.apps) >= len(w_copy.apps)
            assert len(borrowed) <= 2
            assert len(pool.list_entries()) >= len(w_copy.apps)
            mounted_count += 1
        return mounted_count

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_worker, range(8)))

    assert results == [4] * 8
    assert len(pool) >= 9


def test_trace_append_and_usage_thread_safety(tmp_path: Path, monkeypatch: Any) -> None:
    """10 threads sharing one raw_llm_traces.jsonl across LLM + UserSim write exact valid JSON lines."""
    trace_path = tmp_path / "raw_llm_traces.jsonl"
    sem = threading.BoundedSemaphore(4)
    inflight_lock = threading.Lock()
    inflight = 0
    max_seen_inflight = 0

    class _FakeHTTPResponse:
        def __init__(self, payload_bytes: bytes) -> None:
            self._payload = payload_bytes

        def __enter__(self) -> "_FakeHTTPResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return self._payload

    def _fake_urlopen(req: Any, timeout: float = 10.0) -> _FakeHTTPResponse:
        nonlocal inflight, max_seen_inflight
        with inflight_lock:
            inflight += 1
            max_seen_inflight = max(max_seen_inflight, inflight)
        try:
            body = json.loads(req.data.decode("utf-8"))
            user_text = body["messages"][-1]["content"]
            idx = int(user_text.split("tid=")[-1].split()[0])
            time.sleep(0.005)
            is_usersim = "KNOWLEDGE_ITEMS:" in body["messages"][0]["content"]
            content = (
                json.dumps(
                    {
                        "matched_item_ids": ["k1"],
                        "matched_rule_ids": [],
                        "matched_prohibited_ids": [],
                        "out_of_scope": False,
                        "response": f"answer-{idx}",
                    }
                )
                if is_usersim
                else f"reply-{idx}"
            )
            resp_obj = {
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100 + idx, "completion_tokens": 20 + idx},
            }
            return _FakeHTTPResponse(json.dumps(resp_obj).encode("utf-8"))
        finally:
            with inflight_lock:
                inflight -= 1

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    budget = CallBudgetTracker(max_calls=100)
    llm = OpenAICompatibleLLM(
        base_url="http://localhost:9999/v1",
        model="mock-llm",
        api_key="EMPTY",
        budget=budget,
        trace_path=trace_path,
        concurrency_semaphore=sem,
    )
    user_backend = OpenAICompatibleUserBackend(
        base_url="http://localhost:9999/v1",
        model="mock-usersim",
        api_key="EMPTY",
        budget=budget,
        trace_path=trace_path,
        concurrency_semaphore=sem,
    )
    spec = PerturbedTaskSpec(
        task_id="t_trace",
        base_task_id="t_trace",
        scenario_id="sc_trace",
        split="train",
        category="underspecified",
        sub_categories=("U1",),
        original_instruction="Do the thing.",
        perturbed_instruction="Do the thing.",
        knowledge_set=(
            KnowledgeItem(item_id="k1", question_topic="topic", answer="answer-ok", match_keywords=("topic",)),
        ),
    )

    def _run_thread(tid: int) -> None:
        if tid % 2 == 0:
            out = llm.complete(system="sys", user=f"tid={tid} hello")
            assert out == f"reply-{tid}"
        else:
            resp = user_backend.respond(f"question tid={tid}", spec, frozenset())
            assert resp.out_of_scope is False
            assert "k1" in resp.matched_item_ids

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        list(ex.map(_run_thread, range(10)))

    lines = [ln for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 10
    assert max_seen_inflight <= 4

    seen_tids: set[int] = set()
    for ln in lines:
        obj = json.loads(ln)
        raw_q = obj.get("user_preview") or obj.get("question") or ""
        tid = int(raw_q.split("tid=")[-1].split()[0])
        seen_tids.add(tid)
        # Verify each trace line recorded its own thread's exact usage (no cross-thread clobber)
        assert obj["usage"] == {
            "prompt_tokens": 100 + tid,
            "completion_tokens": 20 + tid,
            "total_tokens": 120 + 2 * tid,
        }
    assert seen_tids == set(range(10))


def test_pipeline_funnel_metrics_thread_safety() -> None:
    """8 threads concurrently calling inc() and record_failure() produce exact totals."""
    funnel = PipelineFunnelMetrics()

    def _worker(tid: int) -> None:
        for i in range(25):
            funnel.inc("worlds_attempted")
            funnel.inc("plans_compiled", 2)
            funnel.inc("usersim_checks_passed")
            funnel.record_failure("STAGE", f"err-{tid}-{i}", context=f"ctx-{tid}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_worker, range(8)))

    snap = funnel.to_dict()
    assert snap["worlds_attempted"] == 8 * 25
    assert snap["plans_compiled"] == 8 * 25 * 2
    assert snap["usersim_checks_passed"] == 8 * 25
    assert snap["failure_count"] == 8 * 25
    assert len(snap["failure_events"]) == 8 * 25


@dataclass
class _MockSlot:
    slot_index: int
    archetype: str = "W1_multi_hop_join_mutate"
    complexity_tier: str = "single_write"
    ops: tuple[str, ...] = ()
    is_twin_pair: bool = False
    extra_variants: tuple[tuple[str, ...], ...] = ()


@dataclass
class _MockWorldSchedule:
    world_index: int
    seed: int
    domain_hint: str
    source_mode: str = "synthetic"
    axes: dict[str, Any] = field(default_factory=dict)
    blueprint: dict[str, Any] | None = None
    world_features: dict[str, Any] = field(default_factory=dict)
    task_slots: list[_MockSlot] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"world_index": self.world_index, "domain_hint": self.domain_hint, "slots": len(self.task_slots)}


class _MockOfflineCodegenLLM:
    """Thread-safe offline mock LLM returning valid DeskOps WorldIR and TaskPlanIR JSON."""

    def __init__(self, budget: CallBudgetTracker) -> None:
        self.model = "mock-offline-codegen"
        self.provider = "mock"
        self.failover_events: list[dict[str, str]] = []
        self._budget = budget
        self._lock = threading.Lock()
        self.world_gen_calls: list[str] = []
        self.plan_gen_calls: list[str] = []
        self._base_world = build_deskops_studio_world()

    def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
        req = json.loads(user)
        stage = req.get("stage", "")
        self._budget.record_usage(
            stage=stage, model=self.model, prompt_tokens=10, completion_tokens=10, succeeded=True
        )
        if stage == "1_WORLD_IR_GEN":
            domain_hint = str(req.get("domain_hint") or "deskops")
            with self._lock:
                self.world_gen_calls.append(domain_hint)
            w: WorldIR = self._base_world.model_copy(
                deep=True,
                update={"world_id": f"w_{domain_hint}", "domain": domain_hint},
            )
            return w.model_dump_json()
        if stage == "2_TASK_PLAN_IR_GEN":
            world_id = str(req["world_summary"]["world_id"])
            with self._lock:
                self.plan_gen_calls.append(world_id)
            plan = TaskPlanIR(
                plan_id=f"{world_id}_w1_po_cancel",
                archetype="W1_multi_hop_join_mutate",
                primary_apps=("desk_dir", "desk_procure"),
                target_table="purchase_orders",
                target_pk="PO-401",
                summary_goal="Cancel the open Dell Monitor purchase order in desk_procure.",
                steps=[
                    PlanStepIR(step_id="s1", op="login", app="desk_procure"),
                    PlanStepIR(
                        step_id="s2",
                        op="scan_all",
                        app="desk_procure",
                        endpoint="list_pos",
                        params={"filter": {"status": "open"}, "out_var": "pos"},
                    ),
                    PlanStepIR(
                        step_id="s3",
                        op="filter",
                        params={"in_var": "pos", "where": {"po_id": "PO-401"}, "out_var": "picked"},
                        depends_on=("s2",),
                    ),
                    PlanStepIR(
                        step_id="s4",
                        op="mutate",
                        app="desk_procure",
                        endpoint="cancel_po",
                        params={"in_var": "picked", "row_arg_map": {"po_id": "po_id"}},
                        depends_on=("s3",),
                    ),
                    PlanStepIR(step_id="s5", op="complete", params={"answer": None}, depends_on=("s4",)),
                ],
            )
            return plan.model_dump_json()
        raise ValueError(f"Unexpected stage: {stage!r}")


def _make_mock_schedules(num_worlds: int, slots_per_world: int = 3) -> list[_MockWorldSchedule]:
    slot_ops_cycle: tuple[tuple[str, ...], ...] = (
        (),
        ("F1_bad_target_api_error",),
        ("U1_db_entity_collision",),
    )
    return [
        _MockWorldSchedule(
            world_index=w_idx,
            seed=2025 + w_idx * 97,
            domain_hint=f"domain_{w_idx:02d}",
            task_slots=[
                _MockSlot(slot_index=s_idx, ops=slot_ops_cycle[s_idx % len(slot_ops_cycle)])
                for s_idx in range(slots_per_world)
            ],
        )
        for w_idx in range(num_worlds)
    ]


def test_parallel_wave_checkpointing_sorting_and_resume(tmp_path: Path) -> None:
    """4 concurrent worlds x 3 slots write checkpoints + sorted JSONL; --resume skips all 4 with 0 LLM calls."""
    out_dir = tmp_path / "phase2_out"
    wave = "wave_test"
    wave_dir = out_dir / wave
    ledger_path = out_dir / "budget_ledger.json"
    export_jsonl = out_dir / "exported.jsonl"

    # Run 1: 4 worlds concurrently (world_workers=4, slot_workers=3)
    ledger1 = _load_ledger(ledger_path, reset=True)
    budget1 = CallBudgetTracker(max_calls=500)
    codegen1 = _MockOfflineCodegenLLM(budget1)
    prose1 = OfflineTemplateLLM()
    schedules1 = _make_mock_schedules(4, slots_per_world=3)

    summary1 = run_generation_wave(
        wave=wave,
        out_dir=out_dir,
        world_schedules=schedules1,
        world_uses_secondary=[False] * len(schedules1),
        codegen_llm=codegen1,
        prose_llm=prose1,
        sec_codegen_llm=None,
        sec_prose_llm=None,
        user_backend=DeterministicMockUserBackend(),
        budget=budget1,
        ledger=ledger1,
        ledger_path=ledger_path,
        prior_records=[],
        provider_name="mock",
        domain_split="train",
        min_distractors=0,
        max_distractors=0,
        min_rows=0,
        max_rows=0,
        world_workers=4,
        slot_workers=3,
        resume=False,
        export_jsonl=export_jsonl,
        verify_halo_env=True,
    )

    assert summary1["compiled_task_count"] == 12
    assert summary1["errors"] == []
    assert summary1["halo_env_verification"]["all_passed"] is True
    assert len(codegen1.world_gen_calls) == 4
    assert len(codegen1.plan_gen_calls) == 12

    # Verify per-world checkpoints and per-slot task files on disk
    ckpt_files = sorted(wave_dir.glob("world_*_checkpoint.json"))
    assert [p.name for p in ckpt_files] == [f"world_{i:03d}_checkpoint.json" for i in range(4)]
    for i, ckpt_path in enumerate(ckpt_files):
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        assert ckpt["world_index"] == i
        assert ckpt["completed"] is True
        assert ckpt["tasks_compiled"] == 3
        assert len(ckpt["task_files"]) == 3

    task_files = sorted(wave_dir.glob("task_w*_*.json"))
    assert len(task_files) == 12
    assert ledger_path.is_file()

    # Verify exported JSONL is sorted deterministically by world_idx
    exported_rows1 = load_arrow_jsonl(export_jsonl)
    assert len(exported_rows1) == 12
    world_ids_1 = [json.loads(r.spec_json)["world_ir"]["world_id"] for r in exported_rows1]
    assert world_ids_1 == [f"w_domain_{w:02d}" for w in range(4) for _ in range(3)]

    # Run 2: resume=True with 6 worlds total -> 0 LLM calls for worlds 0..3, only worlds 4..5 run
    ledger2 = _load_ledger(ledger_path, reset=False)
    budget2 = CallBudgetTracker(max_calls=500)
    codegen2 = _MockOfflineCodegenLLM(budget2)
    prose2 = OfflineTemplateLLM()
    schedules2 = _make_mock_schedules(6, slots_per_world=3)

    summary2 = run_generation_wave(
        wave=wave,
        out_dir=out_dir,
        world_schedules=schedules2,
        world_uses_secondary=[False] * len(schedules2),
        codegen_llm=codegen2,
        prose_llm=prose2,
        sec_codegen_llm=None,
        sec_prose_llm=None,
        user_backend=DeterministicMockUserBackend(),
        budget=budget2,
        ledger=ledger2,
        ledger_path=ledger_path,
        prior_records=[],
        provider_name="mock",
        domain_split="train",
        min_distractors=0,
        max_distractors=0,
        min_rows=0,
        max_rows=0,
        world_workers=4,
        slot_workers=3,
        resume=True,
        export_jsonl=export_jsonl,
        verify_halo_env=False,
    )

    assert summary2["resumed_worlds"] == [0, 1, 2, 3]
    assert summary2["compiled_task_count"] == 18
    assert summary2["errors"] == []
    # ZERO LLM calls for the 4 already-checkpointed worlds
    assert sorted(codegen2.world_gen_calls) == ["domain_04", "domain_05"]
    assert sorted(set(codegen2.plan_gen_calls)) == ["w_domain_04", "w_domain_05"]
    assert len(codegen2.plan_gen_calls) == 6

    exported_rows2 = load_arrow_jsonl(export_jsonl)
    assert len(exported_rows2) == 18
    world_ids_2 = [json.loads(r.spec_json)["world_ir"]["world_id"] for r in exported_rows2]
    assert world_ids_2 == [f"w_domain_{w:02d}" for w in range(6) for _ in range(3)]


def test_cli_parallel_flags_parse_defaults_and_overrides() -> None:
    """Verify new CLI concurrency and resume flags parse cleanly with backwards-compatible defaults."""
    defaults = parse_args([])
    assert defaults.world_workers == 6
    assert defaults.slot_workers == 4
    assert defaults.max_inflight_llm == 16
    assert defaults.resume is False

    custom = parse_args(["--world-workers", "2", "--slot-workers", "3", "--max-inflight-llm", "8", "--resume"])
    assert custom.world_workers == 2
    assert custom.slot_workers == 3
    assert custom.max_inflight_llm == 8
    assert custom.resume is True
