"""Kill tests for yunshu_engine/batch_runner.py survivors (hk-mut-engine).

BatchRunner._driver_extra_hash is called unbound on a stub: it only reads apc_semantic_hash, model and the job's fields.
"""

import hashlib
from types import SimpleNamespace

from yunshu_engine.batch_runner import BatchRunner


def _runner(semantic_hash, digest=None, has_bank=True):
    r = BatchRunner.__new__(BatchRunner)
    r.apc_semantic_hash = semantic_hash
    bank = SimpleNamespace(adapter_digest=lambda name: digest) if has_bank else None
    r.model = SimpleNamespace(language_model=SimpleNamespace(row_adapters=bank))
    return r


def _job(prompt_kwargs=None, salt=None, adapter=None, cache_plan=None):
    return SimpleNamespace(
        prompt_kwargs=prompt_kwargs, salt=salt, adapter=adapter, cache_plan=cache_plan
    )


def _hash(text, size):
    return int.from_bytes(
        hashlib.blake2b(text.encode(), digest_size=size).digest(), "little"
    )


def test_media_job_without_its_own_salt_uses_the_model_hash():  # 15
    assert (
        BatchRunner._driver_extra_hash(
            _runner(7), _job(prompt_kwargs={"x": 1}, salt=None)
        )
        == 7
    )


def test_text_job_with_a_salt_uses_the_model_hash():  # 16
    assert (
        BatchRunner._driver_extra_hash(_runner(7), _job(prompt_kwargs=None, salt=5))
        == 7
    )


def test_media_job_keeps_its_own_salt():  # 17
    assert (
        BatchRunner._driver_extra_hash(_runner(7), _job(prompt_kwargs={"x": 1}, salt=5))
        == 5
    )


def test_no_model_hash_means_zero_not_one():  # 18
    assert BatchRunner._driver_extra_hash(_runner(None), _job()) == 0


def test_adapter_digest_none_hashes_as_the_empty_string():  # 19
    got = BatchRunner._driver_extra_hash(_runner(0, digest=None), _job(adapter="ad"))
    assert got == _hash("0:lora:ad:", 8)


def test_adapter_namespace_is_eight_bytes_pinned_on_a_real_digest():  # 20
    got = BatchRunner._driver_extra_hash(_runner(0, digest="dd"), _job(adapter="ad"))
    assert got == _hash("0:lora:ad:dd", 8)
