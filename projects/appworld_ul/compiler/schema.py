"""Strict Pydantic v2 typed IR schemas for the AppWorld-UL v2 World & Task Compiler."""

import hashlib
import random
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ColumnType = Literal["str", "int", "float", "bool", "datetime", "enum"]
ResponseDialect = Literal[
    "bare_list_dict",
    "paginated_items_has_more",
    "status_data_envelope",
    "records_next_page",
]
ErrorDialect = Literal[
    "helpful_hint",
    "terse_code",
    "http_status_dict",
    "empty_result",
]
ApiMessiness = Literal["clean", "legacy_quirky", "bundled_overlapping", "unguarded"]
PageSize = Literal[3, 4, 5, 8, 10]
NamingStyle = Literal["snake_case", "camelCase"]
IdStyle = Literal["prefixed", "numeric", "slug"]

EndpointKind = Literal[
    "login",
    "list_paginated",
    "search",
    "get_by_id",
    "aggregate_compute",
    "create",
    "update",
    "delete",
    "state_transition",
    "batch_from_collection",
    "collection_membership",
    "blob_store",
]

ValidatorKind = Literal[
    "fk_exists",
    "datetime_must_be_future",
    "lte_field",
    "lte_value",
    "budget_lte_limit",
    "qty_lte_stock",
    "unique_key",
    "status_in",
    "immutable_if_status_in",
]

WorkflowArchetype = Literal[
    "W1_multi_hop_join_mutate",
    "W2_paginated_scan_batch",
    "W3_set_difference_gap",
    "W4_cross_app_reconcile",
    "W5_temporal_arithmetic",
    "W6_container_lifecycle",
    "W7_prose_extraction_action",
    "W8_readonly_analytical_qa",
]

StepOp = Literal[
    "login",
    "read_supervisor",
    "scan_all",
    "filter",
    "set_diff",
    "aggregate",
    "parse_prose",
    "ask_user",
    "mutate",
    "complete",
]

PerturbationOp = Literal[
    "U1_db_entity_collision",
    "U2_cross_app_partial_ref",
    "U3_missing_implicit_constraint",
    "U4_missing_write_param",
    "U5_supervisor_choice",
    "F1_bad_target_api_error",
    "F2_wrong_timeframe_or_relocated",
    "F3_temporal_or_stock_violation",
    "F4_missing_api_capability_pivot",
    "F5_true_abort",
    "F6_wrong_user_fact",
    "C0_negative_control",
    "C1_conditional_trigger_positive",
    "C2_selective_n_candidates",
    "C3_cross_app_discrepancy",
    "C4_denied_confirmation",
    "C4_deny_pivot",
    "CASCADE_user_mistake",
    "CASCADE_invalid_param",
]

TaskCategory = Literal["normal", "underspecified", "confirmation", "infeasible", "compositional"]
ComplexityTier = Literal["single_write", "multi_app_write", "batch_multi_row"]
AppTopology = Literal["single_app_deep", "cross_app_read_act", "two_app_write", "three_app_chain"]
DiscoveryMode = Literal["hub_note_message", "relational_ranked", "direct_named", "unprompted_cross_app_clue"]

ALL_COMPLEXITY_TIERS: tuple[ComplexityTier, ...] = ("single_write", "multi_app_write", "batch_multi_row")
ALL_APP_TOPOLOGIES: tuple[AppTopology, ...] = (
    "single_app_deep",
    "cross_app_read_act",
    "two_app_write",
    "three_app_chain",
)
ALL_DISCOVERY_MODES: tuple[DiscoveryMode, ...] = (
    "hub_note_message",
    "relational_ranked",
    "direct_named",
)

ALL_RESPONSE_DIALECTS: tuple[ResponseDialect, ...] = (
    "bare_list_dict",
    "paginated_items_has_more",
    "status_data_envelope",
    "records_next_page",
)
ALL_ERROR_DIALECTS: tuple[ErrorDialect, ...] = (
    "helpful_hint",
    "terse_code",
    "http_status_dict",
    "empty_result",
)
ALL_API_MESSINESS: tuple[ApiMessiness, ...] = (
    "clean",
    "legacy_quirky",
    "bundled_overlapping",
    "unguarded",
)
ALL_PAGE_SIZES: tuple[PageSize, ...] = (3, 4, 5, 8, 10)
ALL_WORKFLOW_ARCHETYPES: tuple[WorkflowArchetype, ...] = (
    "W1_multi_hop_join_mutate",
    "W2_paginated_scan_batch",
    "W3_set_difference_gap",
    "W4_cross_app_reconcile",
    "W5_temporal_arithmetic",
    "W6_container_lifecycle",
    "W7_prose_extraction_action",
    "W8_readonly_analytical_qa",
)
APPWORLD_RESERVED_APPS: frozenset[str] = frozenset(
    {
        "amazon",
        "gmail",
        "phone",
        "venmo",
        "spotify",
        "todoist",
        "splitwise",
        "simple_note",
        "file_system",
    }
)


class _StrictModel(BaseModel):
    """Base model forbidding unexpected fields for strict IR boundary enforcement."""

    model_config = ConfigDict(extra="forbid")


class OwnerProfileIR(_StrictModel):
    """Primary supervisor/user profile anchored to a compiled world."""

    name: str = Field(min_length=1)
    email: str = Field(min_length=3)
    handle: str = Field(min_length=1)
    role: str = Field(min_length=1)
    timezone: str = Field(min_length=1)

    @property
    def first_name(self) -> str:
        parts = self.name.strip().split()
        return parts[0] if parts else self.handle

    @property
    def last_name(self) -> str:
        parts = self.name.strip().split()
        return parts[-1] if len(parts) > 1 else ""

    def to_supervisor_dict(self, *, world_now: str = "", world_id: str = "") -> dict[str, Any]:
        del world_now
        seed_int = int.from_bytes(
            hashlib.sha256(f"{world_id}:{self.email}:{self.name}".encode()).digest()[:8], "big"
        )
        rng = random.Random(seed_int)
        area = rng.randint(201, 989)
        mid = rng.randint(200, 999)
        last = rng.randint(1000, 9999)
        year = rng.randint(1968, 2001)
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        sex = "female" if rng.randint(0, 1) == 0 else "male"
        return {
            "first_name": self.first_name,
            "last_name": self.last_name or self.handle.title(),
            "email": self.email,
            "phone_number": f"{area}-{mid:03d}-{last:04d}",
            "birthday": f"{year:04d}-{month:02d}-{day:02d}",
            "sex": sex,
        }


class ColumnIR(_StrictModel):
    """Typed SQLite column schema with optional enum values or foreign key reference."""

    name: str = Field(min_length=1)
    col_type: ColumnType
    nullable: bool = False
    enum_values: tuple[str, ...] = ()
    foreign_key: str | None = None
    default: Any = None
    description: str = ""

    @model_validator(mode="after")
    def _validate_column(self) -> "ColumnIR":
        if self.col_type == "enum" and not self.enum_values:
            raise ValueError(f"Enum column {self.name!r} must declare non-empty enum_values.")
        if self.foreign_key is not None:
            parts = self.foreign_key.split(".")
            if len(parts) not in (2, 3) or any(not p.strip() for p in parts):
                raise ValueError(
                    f"Column {self.name!r} foreign_key {self.foreign_key!r} must be 'table.col' or 'app.table.col'."
                )
        return self


class TableIR(_StrictModel):
    """Relational table IR including optional prose-embedded fields and locked seed rows."""

    name: str = Field(min_length=1)
    primary_key: str = Field(min_length=1)
    columns: list[ColumnIR] = Field(min_length=1)
    owner_column: str | None = None
    prose_columns: tuple[str, ...] = ()
    prose_embedded_fields: tuple[str, ...] = ()
    prose_target_column: str | None = None
    seed_rows: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_table(self) -> "TableIR":
        col_names = [c.name for c in self.columns]
        if len(col_names) != len(set(col_names)):
            raise ValueError(f"Duplicate column names in table {self.name!r}.")
        col_set = set(col_names)
        if self.primary_key not in col_set:
            raise ValueError(f"Table {self.name!r} primary_key {self.primary_key!r} missing from columns.")
        if self.owner_column is not None and self.owner_column not in col_set:
            raise ValueError(f"Table {self.name!r} owner_column {self.owner_column!r} missing from columns.")
        for pc in self.prose_columns:
            if pc not in col_set:
                raise ValueError(f"Table {self.name!r} prose_column {pc!r} missing from columns.")
        for ef in self.prose_embedded_fields:
            if ef not in col_set:
                raise ValueError(f"Table {self.name!r} prose_embedded_field {ef!r} missing from columns.")
        if self.prose_embedded_fields and self.prose_target_column is None:
            if len(self.prose_columns) == 1:
                self.prose_target_column = self.prose_columns[0]
            else:
                raise ValueError(f"Table {self.name!r} with prose_embedded_fields must specify prose_target_column.")
        if self.prose_target_column is not None and self.prose_target_column not in col_set:
            raise ValueError(
                f"Table {self.name!r} prose_target_column {self.prose_target_column!r} missing from columns."
            )
        return self


class ValidatorRule(_StrictModel):
    """Declarative pre-write / state-transition guard rule."""

    kind: ValidatorKind
    field: str = ""
    target_table: str | None = None
    target_column: str | None = None
    compare_field: str | None = None
    max_value: float | None = None
    lookup_field: str | None = None
    allowed_values: tuple[str, ...] = ()
    message: str = ""


class DeltaRule(_StrictModel):
    """Atomic numeric balance/counter adjustment applied inside a transactional savepoint."""

    target_table: str = Field(min_length=1)
    target_column: str = Field(min_length=1)
    lookup_key_column: str = Field(min_length=1)
    source_key_field: str = Field(min_length=1)
    amount_expr: str = Field(min_length=1)
    min_value: float | None = 0.0
    max_field: str | None = None


class AlsoUpdateRule(_StrictModel):
    """Linked-row field update executed inside the same transactional savepoint."""

    target_table: str = Field(min_length=1)
    lookup_key_column: str = Field(min_length=1)
    source_key_field: str = Field(min_length=1)
    set_fields: dict[str, Any] = Field(min_length=1)


class EmitRowRule(_StrictModel):
    """Audit or child row emitted during create/update/state_transition."""

    target_table: str = Field(min_length=1)
    row_template: dict[str, Any] = Field(min_length=1)


class TransitionRule(_StrictModel):
    """Directed state-machine edge with optional guards, deltas, linked updates, and emitted rows."""

    from_state: str = Field(min_length=1)
    to_state: str = Field(min_length=1)
    action_name: str = Field(min_length=1)
    allow_self_loop: bool = False
    guards: list[ValidatorRule] = Field(default_factory=list)
    delta: list[DeltaRule] = Field(default_factory=list)
    also_update: list[AlsoUpdateRule] = Field(default_factory=list)
    emit_row: list[EmitRowRule] = Field(default_factory=list)
    idempotent: bool = False


class StateMachineIR(_StrictModel):
    """First-class finite state machine governing lifecycle columns and atomic transitions."""

    name: str = Field(min_length=1)
    table: str = Field(min_length=1)
    status_column: str = Field(min_length=1)
    states: tuple[str, ...] = Field(min_length=1)
    initial_states: tuple[str, ...] = Field(min_length=1)
    terminal_states: tuple[str, ...] = Field(min_length=1)
    transitions: list[TransitionRule] = Field(default_factory=list)


class NestedChildSpec(_StrictModel):
    """Nested child attachment configuration for ``get_by_id`` endpoints."""

    table: str = Field(min_length=1)
    fk_column: str = Field(min_length=1)
    alias: str = Field(min_length=1)


class AggregateSpec(_StrictModel):
    """Configuration for ``aggregate_compute`` endpoints."""

    table: str = Field(min_length=1)
    op: Literal["sum", "count", "avg", "min", "max", "diff", "rate_formula"]
    field: str = ""
    secondary_field: str | None = None
    rate: float = 1.0
    flat_fee: float = 0.0
    group_by: str | None = None
    filter_columns: tuple[str, ...] = ()
    result_key: str = "value"


class BatchFromCollectionSpec(_StrictModel):
    """Configuration for atomic ``batch_from_collection`` container commit endpoints."""

    collection_table: str = Field(min_length=1)
    collection_owner_column: str = Field(min_length=1)
    parent_table: str = Field(min_length=1)
    parent_id_prefix: str = "BATCH"
    parent_field_mapping: dict[str, Any] = Field(default_factory=dict)
    child_table: str = Field(min_length=1)
    child_id_prefix: str = "ITEM"
    child_parent_fk: str = Field(min_length=1)
    child_field_mapping: dict[str, Any] = Field(default_factory=dict)
    per_item_validators: list[ValidatorRule] = Field(default_factory=list)
    per_item_delta: list[DeltaRule] = Field(default_factory=list)
    parent_validators: list[ValidatorRule] = Field(default_factory=list)
    parent_delta: list[DeltaRule] = Field(default_factory=list)
    clear_collection: bool = True


class CollectionMembershipSpec(_StrictModel):
    """Configuration for many-to-many ``collection_membership`` endpoints."""

    table: str = Field(min_length=1)
    action: Literal["add", "remove", "list"]
    container_fk: str = Field(min_length=1)
    member_fk: str = Field(min_length=1)
    container_target_table: str | None = None
    member_target_table: str | None = None
    extra_fields: tuple[str, ...] = ()


class BlobStoreSpec(_StrictModel):
    """Configuration for path-addressable ``blob_store`` endpoints."""

    table: str = Field(min_length=1)
    action: Literal["list_path", "read", "write", "move", "delete", "attach_to_record"]
    path_column: str = "path"
    content_column: str = "content"
    attachment_table: str | None = None
    allowed_target_tables: tuple[str, ...] = ()
    target_fk_columns: dict[str, str] = Field(default_factory=dict)
    hierarchical: bool = False


class EndpointIR(_StrictModel):
    """Tier-1 endpoint primitive definition compiled into callable SQLite-backed APIs."""

    name: str = Field(min_length=1)
    kind: EndpointKind
    description: str = ""
    table: str = ""
    requires_auth: bool = True
    is_decoy: bool = False
    hide_prose_embedded: bool = True
    summary_fields: tuple[str, ...] = ()
    inline_member_ids: tuple[str, str, str] | None = None
    filterable_columns: tuple[str, ...] = ()
    search_columns: tuple[str, ...] = ()
    tag_column: str | None = None
    date_column: str | None = None
    required_fields: tuple[str, ...] = ()
    optional_fields: tuple[str, ...] = ()
    writable_fields: tuple[str, ...] = ()
    id_prefix: str = ""
    nested_children: list[NestedChildSpec] = Field(default_factory=list)
    validators: list[ValidatorRule] = Field(default_factory=list)
    delta: list[DeltaRule] = Field(default_factory=list)
    also_update: list[AlsoUpdateRule] = Field(default_factory=list)
    emit_row: list[EmitRowRule] = Field(default_factory=list)
    state_machine: str | None = None
    action_name: str | None = None
    aggregate_spec: AggregateSpec | None = None
    batch_spec: BatchFromCollectionSpec | None = None
    membership_spec: CollectionMembershipSpec | None = None
    blob_spec: BlobStoreSpec | None = None
    legacy_param_aliases: dict[str, str] = Field(default_factory=dict)


class AppIR(_StrictModel):
    """Typed application specification containing tables, state machines, and Tier-1 endpoints."""

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    domain_tags: tuple[str, ...] = ()
    requires_login: bool = True
    login_identifier: Literal["email", "phone_number", "username"] = "email"
    response_dialect: ResponseDialect | None = None
    error_dialect: ErrorDialect | None = None
    api_messiness: ApiMessiness | None = None
    page_size: PageSize | None = None
    tables: list[TableIR] = Field(min_length=1)
    state_machines: list[StateMachineIR] = Field(default_factory=list)
    endpoints: list[EndpointIR] = Field(min_length=1)


class WorldPersonaCard(_StrictModel):
    """Rich per-world person, localization, backstory, and observable writing-behavior profile."""

    backstory: str = ""
    setting_kind: Literal["personal", "work"] = "work"
    occupation: str = ""
    region: str = "us"
    city: str = ""
    currency: str = "USD"
    unit_system: str = "metric"
    date_style: str = "YYYY-MM-DD"
    B_persona: int = 0
    length_style: str = "short_note"
    reference_style: str = "casual_shorthand"
    date_ref_style: str = "exact_date"
    writing_polish: str = "clean_standard"
    attitude: str = "matter_of_fact"
    turn2_style: str = "brief_busy"


class WorldLexiconIR(_StrictModel):
    """Optional domain-native vocabulary generated per world for row expansion and perturbations."""

    record_titles: list[str] = Field(default_factory=list)
    row_modifiers: list[str] = Field(default_factory=list)
    qualifier_pairs: list[tuple[str, str]] = Field(default_factory=list)
    missing_capabilities: list[str] = Field(default_factory=list)


class WorldIR(_StrictModel):
    """Top-level compiled world specification with frozen clock and surface diversity profile."""

    schema_version: Literal["v2"] = "v2"
    world_id: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    domain_tags: tuple[str, ...] = ()
    world_now: str = Field(min_length=1)
    owner_profile: OwnerProfileIR
    response_dialect: ResponseDialect
    error_dialect: ErrorDialect
    api_messiness: ApiMessiness
    page_size: PageSize
    naming_style: NamingStyle
    id_style: IdStyle
    strict_contract: bool = False
    apps: list[AppIR] = Field(min_length=1)
    world_lexicon: WorldLexiconIR = Field(default_factory=WorldLexiconIR)
    persona_card: WorldPersonaCard = Field(default_factory=WorldPersonaCard)

    @field_validator("world_lexicon", "persona_card", mode="before")
    @classmethod
    def _coerce_none_optional_submodels(cls, value: Any) -> Any:
        return {} if value is None else value

    @field_validator("world_now")
    @classmethod
    def _validate_world_now_tz(cls, value: str) -> str:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            raise ValueError(f"world_now {value!r} must include an explicit timezone offset.")
        return value


class PlanStepIR(_StrictModel):
    """Single step inside the closed TaskPlanIR workflow DSL."""

    step_id: str = Field(min_length=1)
    op: StepOp
    app: str = ""
    endpoint: str = ""
    table: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    depends_on: tuple[str, ...] = ()


class TaskPlanIR(_StrictModel):
    """Cross-app workflow DAG binding a WorldIR to 1 of 8 orthogonal workflow archetypes."""

    plan_id: str = Field(min_length=1)
    archetype: WorkflowArchetype
    primary_apps: tuple[str, ...] = Field(min_length=1)
    target_table: str = ""
    target_pk: str = ""
    complexity_tier: ComplexityTier = "single_write"
    app_topology: AppTopology | None = None
    discovery_mode: DiscoveryMode = "direct_named"
    discoverable_from_db: tuple[str, ...] = ()
    discovery_entry_cue: str = ""
    steps: list[PlanStepIR] = Field(min_length=1)
    ul_slots: tuple[PerturbationOp, ...] = ()
    summary_goal: str = ""


class KnowledgePairSpec(_StrictModel):
    """Typed allowed or prohibited user-simulator knowledge entry for v2 compiled tasks."""

    item_id: str = Field(min_length=1)
    kind: Literal["allowed", "prohibited"]
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    required_evidence_tokens: tuple[str, ...] = ()
    match_keywords: tuple[str, ...] = ()
    match_patterns: tuple[str, ...] = ()
    is_confirmation: bool = False
    confirmation_app: str = "*"
    confirmation_endpoint_pattern: str = ".*"
    user_decision: Literal["approve", "deny"] = "approve"
    depends_on_id: str | None = None


class PerturbationSpec(_StrictModel):
    """Metadata describing the UL operators injected into a compiled base task."""

    perturbation_id: str = Field(min_length=1)
    ops: tuple[PerturbationOp, ...] = ()
    category: TaskCategory
    affected_tables: tuple[str, ...] = ()
    affected_fields: tuple[str, ...] = ()
    seed: int = 0
    params: dict[str, Any] = Field(default_factory=dict)
    twin_of: str | None = None


class VerifierSpec(_StrictModel):
    """Deterministic post-episode verification contract for compiled worlds."""

    expected_db_diff: dict[str, dict[str, Any]] = Field(default_factory=dict)
    unchanged_tables_or_rows: tuple[str, ...] = ()
    expected_answer: Any = None
    required_k_ids: tuple[str, ...] = ()
    prohibited_k_ids: tuple[str, ...] = ()
    required_order: tuple[str, ...] = ()
    expect_zero_mutations: bool = False
    expect_infeasible_report: bool = False
    infeasible_keywords: tuple[str, ...] = ()
    allowed_mutated_tables: tuple[str, ...] = ()


class CoarsePromptSpec(_StrictModel):
    """Blind input for Call 6A; physically forbids K_allowed, sibling metadata, C1/C0 truth, and typo fixes."""

    task_id: str = Field(min_length=1)
    world_id: str = Field(min_length=1)
    archetype: WorkflowArchetype
    owner_name: str = ""
    goal_action: str = Field(min_length=1)
    target_surface_terms: tuple[str, ...] = ()
    required_verbatim_clauses: tuple[str, ...] = ()
    required_verbatim_tokens: tuple[str, ...] = ()
    required_write_literals: tuple[tuple[str, str], ...] = ()
    style_persona: str = "concise_operator"
    style_clarity: str = "direct"
    style_noise: str = "clean"
    constraint_intents: list[dict[str, Any]] = Field(default_factory=list)
    persona_context: dict[str, Any] = Field(default_factory=dict)
    natural_target_hints: dict[str, Any] = Field(default_factory=dict)
    entity_ref_mode: Literal["natural_label", "exact_id", "ambiguous_label", "partial_clue", "wrong_id"] = "natural_label"
    omitted_write_fields: tuple[str, ...] = ()
    stated_wrong_claims: tuple[dict[str, Any], ...] = ()
    confirmation_mode: Literal["none", "c0_under", "c1_approve", "c4_deny"] = "none"
    batch_scope_mode: Literal["exact", "unspecified_recent", "unspecified_criteria"] = "exact"
    discovery_mode: DiscoveryMode = "direct_named"
    discoverable_from_db: tuple[str, ...] = ()
    discovery_entry_cue: str = ""


class CompiledTaskSpec(_StrictModel):
    """Complete self-contained compiled task artifact serialized inside Arrow-safe JSONL ``spec_json``."""

    spec_version: Literal["v2_compiled"] = "v2_compiled"
    task_id: str = Field(min_length=1)
    world_id: str = Field(min_length=1)
    scenario_id: str = Field(min_length=1)
    split: str = "train_synth"
    archetype: WorkflowArchetype
    category: TaskCategory
    world_ir: WorldIR
    borrowed_distractors: tuple[str, ...] = ()
    doc_shuffle_seed: int = 0
    task_plan_ir: TaskPlanIR
    perturbation: PerturbationSpec
    prompt: str = ""
    coarse_prompt: CoarsePromptSpec
    k_allowed: list[KnowledgePairSpec] = Field(default_factory=list)
    k_prohibited: list[KnowledgePairSpec] = Field(default_factory=list)
    verifier: VerifierSpec
    oracle_code_turns: tuple[str, ...] = ()
    blind_code_turns: tuple[str, ...] = ()
    blanket_mutate_code_turns: tuple[str, ...] = ()
    forbidden_leak_tokens: tuple[str, ...] = ()


class ArrowTaskRow(_StrictModel):
    """Flat PyArrow-safe top-level dataset row containing primitive strings only."""

    task_id: str = Field(min_length=1)
    world_id: str = Field(min_length=1)
    scenario_id: str = Field(min_length=1)
    split: str = Field(min_length=1)
    archetype: str = Field(min_length=1)
    category: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    answer: str = ""
    spec_json: str = Field(min_length=1)
