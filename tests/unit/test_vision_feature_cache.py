"""SPEC-90 part 2: encoded images are kept by content, so a turn encodes only its new ones, in slices."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine.feature_cache import FeatureStore, default_bytes

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from mlx_vlm.models.qwen3_vl.config import VisionConfig  # noqa: E402
from mlx_vlm.models.qwen3_vl.vision import VisionModel  # noqa: E402

from tests.support.tf32 import without_tf32
from yunshu_engine import media_keys  # noqa: E402
from yunshu_engine.batch_runner import BatchRunner  # noqa: E402
from yunshu_engine.vision_steps import image_tower_steps, tower_supported  # noqa: E402


def _drain(gen):
    yields = 0
    while True:
        try:
            next(gen)
            yields += 1
        except StopIteration as done:
            return done.value, yields


def _tower(**over):
    mx.random.seed(0)
    cfg = VisionConfig(
        depth=3,
        hidden_size=64,
        intermediate_size=128,
        out_hidden_size=32,
        num_heads=4,
        patch_size=4,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=64,
        deepstack_visual_indexes=[],
        **over,
    )
    vt = VisionModel(cfg)
    mx.eval(vt.parameters())
    return vt


def _pixels(grid, seed):
    t, h, w = grid
    mx.random.seed(seed)
    return mx.random.normal((t * h * w, 3 * 2 * 4 * 4))


@without_tf32  # M5 NAX: fp32 matmul in TF32 differs more between splits than the tolerance
def test_images_encoded_one_at_a_time_in_slices_match_the_upstream_batch():
    vt = _tower()
    grids = [(1, 4, 6), (1, 8, 4)]
    pixels = [_pixels(g, i + 1) for i, g in enumerate(grids)]
    batch = vt(mx.concatenate(pixels), mx.array(grids))[0]
    mx.eval(batch)
    alone = []
    for px, grid in zip(pixels, grids, strict=True):
        out, yields = _drain(image_tower_steps(vt, px, mx.array([grid]), slice_s=1e-9))
        assert yields == 3  # one per block: a decode round fits between any two
        alone.append(out)
    assert mx.allclose(mx.concatenate(alone), batch, atol=1e-5).item()
    assert (
        _drain(image_tower_steps(vt, pixels[0], mx.array([grids[0]]), slice_s=0))[1]
        == 0
    )


def test_only_a_tower_it_reproduces_without_deepstack_keeps_features():
    assert tower_supported(SimpleNamespace(vision_tower=_tower()))
    assert not tower_supported(SimpleNamespace(vision_tower=object()))
    assert not tower_supported(SimpleNamespace())
    deep = SimpleNamespace(deepstack_visual_indexes=[1])
    assert not tower_supported(SimpleNamespace(vision_tower=deep))


def test_a_new_turn_encodes_only_its_new_image(tmp_path, monkeypatch):
    vt = _tower()
    paths = []
    for i in range(3):
        path = tmp_path / f"{i}.png"
        path.write_bytes(bytes([i]) * 64)
        paths.append(str(path))
    grid = (1, 4, 6)
    encoded = []

    def steps(tower, pixels, grid_thw, *, slice_s):
        encoded.append(int(pixels.shape[0]))
        return (yield from image_tower_steps(tower, pixels, grid_thw, slice_s=slice_s))

    monkeypatch.setattr("yunshu_engine.vision_steps.image_tower_steps", steps)
    runner = BatchRunner.__new__(BatchRunner)
    runner.feature_store = FeatureStore(1 << 20)
    pixels = [_pixels(grid, i + 1) for i in range(3)]

    digests = runner._finish_digests(paths, runner._start_digests(paths))

    def turn(n):
        out, _ = _drain(
            runner._stored_feature_steps(
                vt, mx.concatenate(pixels[:n]), mx.array([grid] * n), digests[:n], 0.0
            )
        )
        return out

    first = turn(2)
    assert len(encoded) == 2
    second = turn(3)
    assert len(encoded) == 3  # only the third image ran the tower
    assert mx.array_equal(second[: first.shape[0]], first)
    assert second.shape[0] == 3 * first.shape[0] // 2
    assert runner.feature_store.nbytes() == second.nbytes


def test_the_store_is_bounded_in_bytes_and_gives_back_oldest_first():
    one = mx.zeros((4, 8), dtype=mx.float32)  # 128 B
    store = FeatureStore(300)
    for key in "abc":
        store.put((key,), one)
    assert len(store) == 2 and store.nbytes() == 256
    assert store.get(("a",)) is None and store.get(("b",)) is not None
    assert store.reclaim(1) == 128  # "c": "b" was used since
    assert store.get(("c",)) is None and store.get(("b",)) is not None
    store.put(("big",), mx.zeros((100,), dtype=mx.float32))
    assert store.get(("big",)) is None  # larger than the whole bound
    assert FeatureStore(0).reclaim(1) == 0


def test_no_request_can_change_what_another_one_is_handed():
    store = FeatureStore(1 << 20)
    made = mx.ones((4, 8))
    mx.eval(made)
    store.put(("a",), made)
    made[0] = 7.0  # the request that encoded it goes on to write into its own array
    first = store.get(("a",))
    assert first is not made and first is not store._entries[("a",)]
    first[1] = 9.0
    first += 1.0
    mx.eval(made, first)
    again = store.get(("a",))
    mx.eval(again)
    assert again is not first and mx.array_equal(again, mx.ones((4, 8))).item()
    assert (
        first[1, 0].item() == 10.0
    )  # the writes did happen, to that request's array only


def test_a_single_image_prompt_is_not_handed_the_stored_array(tmp_path):
    vt = _tower()
    runner = BatchRunner.__new__(BatchRunner)
    runner.feature_store = FeatureStore(1 << 20)
    grid = (1, 4, 6)

    def turn():
        gen = runner._stored_feature_steps(
            vt, _pixels(grid, 1), mx.array([grid]), [b"d" * 32], 0.0
        )
        return _drain(gen)[0]

    first = turn()
    original = mx.array(first)
    mx.eval(original)
    second = turn()
    second[:] = 0.0
    mx.eval(second)
    assert mx.array_equal(turn(), original).item()


def test_a_file_that_changes_while_it_is_read_is_encoded_and_not_stored():
    vt = _tower()
    runner = BatchRunner.__new__(BatchRunner)
    runner.feature_store = FeatureStore(1 << 20)
    grid = (1, 4, 6)
    out, _ = _drain(
        runner._stored_feature_steps(vt, _pixels(grid, 1), mx.array([grid]), None, 0.0)
    )
    assert out.shape[0] == 6 and len(runner.feature_store) == 0


def test_the_digest_is_taken_around_the_processor_and_passed_on(tmp_path, monkeypatch):
    vt = _tower()
    path = tmp_path / "a.png"
    path.write_bytes(b"A" * 64)
    grid = (1, 4, 6)
    rewrite = {"now": False}

    def prepare_inputs(processor, **kwargs):
        if rewrite["now"]:
            path.write_bytes(b"B" * 64)
        return {"pixel_values": _pixels(grid, 1), "image_grid_thw": mx.array([grid])}

    monkeypatch.setattr("mlx_vlm.utils.prepare_inputs", prepare_inputs)
    runner = BatchRunner.__new__(BatchRunner)
    runner.processor = None
    runner.model = SimpleNamespace(config=SimpleNamespace(), vision_tower=vt)
    runner.feature_store = FeatureStore(1 << 20)

    def staged():
        return _drain(runner.vision_feature_steps("p", [str(path)], 0.0))[0]

    raw, features, digests = staged()
    assert digests == [media_keys.file_digest(str(path))]
    assert len(runner.feature_store) == 1
    rewrite["now"] = True
    path.write_bytes(b"C" * 64)
    assert staged()[2] is None and len(runner.feature_store) == 1


def test_pressure_gives_features_back_before_the_prefix_cache():
    runner = BatchRunner.__new__(BatchRunner)
    store = runner.feature_store = FeatureStore(1 << 20)
    for key in "ab":
        store.put((key,), mx.zeros((4, 8)))  # 128 B each
    asked = []
    runner.apc_manager = SimpleNamespace(shed_ram=lambda n: asked.append(n) or n)
    runner._last_shed = 0.0
    runner.memory_gate = SimpleNamespace(
        pressure_shortfall=lambda: 100, sheds=0, shed_bytes=0
    )
    runner._shed_under_pressure()
    assert len(store) == 1 and not asked  # the oldest entry was enough
    runner._last_shed = 0.0
    runner.memory_gate = SimpleNamespace(
        pressure_shortfall=lambda: 500, sheds=0, shed_bytes=0
    )
    runner._shed_under_pressure()
    assert len(store) == 0 and asked == [372]


def test_the_default_bound_follows_the_models_feature_width():
    big = 1 << 40
    assert default_bytes(2048, big) == 64 * 4608 * 2048 * 2
    assert default_bytes(4096, big) == 2 * default_bytes(2048, big)
    assert default_bytes(2048, 16 << 30) == (16 << 30) // 50
