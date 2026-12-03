"""Clean-room deterministic AppWorld-UL v2 World & Task Compiler Engine."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from projects.appworld_ul.compiler.llm_codegen import (
        compile_world_and_tasks_pipeline,
        generate_task_plan_ir,
        generate_world_ir,
    )

from projects.appworld_ul.compiler.distribution import (
    build_realized_distribution_summary,
    compute_realized_distribution,
)
from projects.appworld_ul.compiler.providers import (
    BudgetExceededError,
    CallBudgetTracker,
    load_provider_registry,
    resolve_provider_config,
)
from projects.appworld_ul.compiler.schema import (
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
    "DeltaRule",
    "EmitRowRule",
    "EndpointIR",
    "EndpointKind",
    "ErrorDialect",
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
    "SecretNotFoundError",
    "StateMachineIR",
    "StepOp",
    "TableIR",
    "TaskCategory",
    "TaskPlanIR",
    "TransitionRule",
    "ValidatorKind",
    "ValidatorRule",
    "VerifierSpec",
    "WorkflowArchetype",
    "WorldIR",
    "compile_world_and_tasks_pipeline",
    "compute_realized_distribution",
    "generate_task_plan_ir",
    "generate_world_ir",
    "build_realized_distribution_summary",
    "load_provider_registry",
    "parse_secrets_dirs",
    "redact_secrets",
    "resolve_provider_config",
    "resolve_secret",
]
