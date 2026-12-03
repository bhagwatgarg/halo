"""Clean-room deterministic AppWorld-UL v2 World & Task Compiler Engine."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from projects.appworld_ul.compiler.llm_codegen import (
        compile_world_and_tasks_pipeline,
        generate_task_plan_ir,
        generate_world_ir,
    )

from projects.appworld_ul.compiler.axes import load_datagen_axes
from projects.appworld_ul.compiler.distribution import (
    HELDOUT_EVAL_SYNTHETIC_DOMAINS,
    SYNTHETIC_DOMAIN_CATALOG,
    TRAIN_SYNTHETIC_DOMAINS,
    build_realized_distribution_summary,
    compute_realized_distribution,
    get_synthetic_domains,
    sample_compatible_op_compositions,
)
from projects.appworld_ul.compiler.prose import (
    USER_VOICE_STYLES,
    VOICE_STYLE_GUIDANCE,
    select_voice_style,
)
from projects.appworld_ul.compiler.providers import (
    BudgetExceededError,
    CallBudgetTracker,
    load_provider_registry,
    resolve_provider_config,
)
from projects.appworld_ul.compiler.row_expander import expand_world_rows
from projects.appworld_ul.compiler.schema import (
    ALL_COMPLEXITY_TIERS,
    APPWORLD_RESERVED_APPS,
    AggregateSpec,
    AlsoUpdateRule,
    ApiMessiness,
    AppIR,
    ArrowTaskRow,
    BatchFromCollectionSpec,
    BlobStoreSpec,
    CoarsePromptSpec,
    CollectionMembershipSpec,
    ColumnIR,
    ColumnType,
    CompiledTaskSpec,
    ComplexityTier,
    DeltaRule,
    EmitRowRule,
    EndpointIR,
    EndpointKind,
    ErrorDialect,
    IdStyle,
    KnowledgePairSpec,
    NamingStyle,
    NestedChildSpec,
    OwnerProfileIR,
    PageSize,
    PerturbationOp,
    PerturbationSpec,
    PlanStepIR,
    ResponseDialect,
    StateMachineIR,
    StepOp,
    TableIR,
    TaskCategory,
    TaskPlanIR,
    TransitionRule,
    ValidatorKind,
    ValidatorRule,
    VerifierSpec,
    WorkflowArchetype,
    WorldIR,
    WorldLexiconIR,
    WorldPersonaCard,
)
from projects.appworld_ul.compiler.secrets import (
    SecretNotFoundError,
    parse_secrets_dirs,
    redact_secrets,
    resolve_secret,
)

_LAZY_LLM_CODEGEN_EXPORTS = frozenset(
    {
        "compile_world_and_tasks_pipeline",
        "generate_task_plan_ir",
        "generate_world_ir",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_LLM_CODEGEN_EXPORTS:
        from projects.appworld_ul.compiler import llm_codegen  # noqa: PLC0415

        return getattr(llm_codegen, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALL_COMPLEXITY_TIERS",
    "APPWORLD_RESERVED_APPS",
    "AggregateSpec",
    "AlsoUpdateRule",
    "ApiMessiness",
    "AppIR",
    "ArrowTaskRow",
    "BatchFromCollectionSpec",
    "BlobStoreSpec",
    "CoarsePromptSpec",
    "CollectionMembershipSpec",
    "BudgetExceededError",
    "CallBudgetTracker",
    "ColumnIR",
    "ColumnType",
    "CompiledTaskSpec",
    "ComplexityTier",
    "DeltaRule",
    "EmitRowRule",
    "EndpointIR",
    "EndpointKind",
    "ErrorDialect",
    "HELDOUT_EVAL_SYNTHETIC_DOMAINS",
    "IdStyle",
    "KnowledgePairSpec",
    "NamingStyle",
    "NestedChildSpec",
    "OwnerProfileIR",
    "PageSize",
    "PerturbationOp",
    "PerturbationSpec",
    "PlanStepIR",
    "ResponseDialect",
    "SYNTHETIC_DOMAIN_CATALOG",
    "SecretNotFoundError",
    "StateMachineIR",
    "StepOp",
    "TRAIN_SYNTHETIC_DOMAINS",
    "TableIR",
    "TaskCategory",
    "TaskPlanIR",
    "TransitionRule",
    "USER_VOICE_STYLES",
    "VOICE_STYLE_GUIDANCE",
    "ValidatorKind",
    "ValidatorRule",
    "VerifierSpec",
    "WorkflowArchetype",
    "WorldIR",
    "WorldLexiconIR",
    "WorldPersonaCard",
    "compile_world_and_tasks_pipeline",
    "compute_realized_distribution",
    "expand_world_rows",
    "generate_task_plan_ir",
    "generate_world_ir",
    "get_synthetic_domains",
    "build_realized_distribution_summary",
    "load_datagen_axes",
    "load_provider_registry",
    "parse_secrets_dirs",
    "redact_secrets",
    "resolve_provider_config",
    "resolve_secret",
    "sample_compatible_op_compositions",
    "select_voice_style",
]
