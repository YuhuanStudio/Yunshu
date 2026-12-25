"""A tiny checkpoint stores the floating dtypes of the real one where a profile asks for it."""

from yunshu_verify import tinyckpt


def test_only_floating_tensors_of_another_dtype_are_recast():
    real = {
        "a": ("F16", [1]),
        "b": ("F32", [1]),
        "c": ("BF16", [1]),
        "d": ("U32", [1]),
    }
    tiny = {
        "a": "bfloat16",
        "b": "bfloat16",
        "c": "bfloat16",
        "d": "uint32",
        "e": "bfloat16",
    }
    assert tinyckpt.mirrored_dtypes(tiny, real) == {"a": "float16", "b": "float32"}
    assert tinyckpt.PROFILES["gemma3"]["mirror_dtypes"]
    assert tinyckpt.PROFILES["qwen35_moe"]["mirror_dtypes"]
