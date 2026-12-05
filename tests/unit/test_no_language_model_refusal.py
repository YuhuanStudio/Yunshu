"""An mlx-vlm architecture with no language model (detector, segmenter, encoder) is refused at load with the reason."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine.engine_load import refuse_without_language_model


def test_a_model_without_language_model_is_refused_with_its_type_and_the_reason():
    with pytest.raises(
        RuntimeError,
        match=r"'rfdetr'.*no language model.*autoregressive language and vision-language",
    ):
        refuse_without_language_model(SimpleNamespace(), {"model_type": "rfdetr"})


def test_a_model_with_a_language_model_passes():
    refuse_without_language_model(
        SimpleNamespace(language_model=object()), {"model_type": "llama"}
    )
