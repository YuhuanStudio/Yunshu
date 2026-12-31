"""Yunshu L4 Engine — inference (LLM / VLM / audio / image)."""

from .log_records import install as _install_log_records

# a kept log record must not keep a model: records of yunshu loggers carry text only
_install_log_records()

__all__ = [
    "EngineConfig",
    "RequestOutput",
]


def __getattr__(name):
    """Lazy imports for heavy modules — only loaded when accessed."""
    _lazy = {
        "EngineConfig": ".types",
        "RequestOutput": ".request",
        "ConstrainedSampler": ".json_schema",
        "JsonSchemaConstraint": ".json_schema",
        "JsonState": ".json_schema",
        "apply_json_constraint": ".json_schema",
        "make_constrained_sampler": ".json_schema",
        "ModelManager": ".model_manager",
        "ModelType": ".model_manager",
        "Request": ".request",
        "RequestStatus": ".request",
        "SamplingParams": ".request",
    }
    if name in _lazy:
        import importlib

        module = importlib.import_module(_lazy[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
