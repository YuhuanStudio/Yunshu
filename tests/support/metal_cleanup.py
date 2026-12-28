"""Allocator cleanup used between model cases, with shared diagnostics for its Metal regression."""


def release_metal_state() -> None:
    """Drop this process's freed MLX buffers and cycles so one case's memory cannot make the next case's admission refuse."""
    import gc

    import mlx.core as mx

    gc.collect()
    mx.clear_cache()


def _gib(n) -> str:
    return "n/a" if n is None else f"{int(n) / (1 << 30):.2f} GiB"


def metal_numbers() -> str:
    """The raw numbers the admission gate compares, for a refusal message."""
    import mlx.core as mx

    from yunshu_engine import memory_admission as ma

    return (
        f"limit={_gib(ma.gate_limit(None, ma.working_set_bytes()))} "
        f"active={_gib(mx.get_active_memory())} cache={_gib(mx.get_cache_memory())} "
        f"footprint={_gib(ma.process_footprint())}"
    )
