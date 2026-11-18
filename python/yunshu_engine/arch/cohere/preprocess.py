"""Cohere Command-R Vision image preprocessing (the cohere family's media preprocessor)."""

from typing import Any

from yunshu_engine.model_preprocessor import (
    ModelPreprocessor,
    PreprocessedInput,
    PreprocessorType,
)


class CohereVisionPreprocessor(ModelPreprocessor):
    """Handles Cohere Command-R Vision image preprocessing.

    Cohere2VisionForConditionalGeneration uses ViT + adapter layers.
    """

    model_family = "cohere_vision"
    input_type = PreprocessorType.IMAGE

    def __init__(self, image_size: int = 384, patch_size: int = 14) -> None:
        self._image_size = image_size
        self._patch_size = patch_size

    def preprocess(self, raw_input: Any, **kwargs) -> PreprocessedInput:
        num_patches = (self._image_size // self._patch_size) ** 2

        return PreprocessedInput(
            input_type=PreprocessorType.IMAGE,
            model_family=self.model_family,
            token_ids=[],  # Placeholder: vision encoder not yet integrated
            original_tokens=1,
            processed_tokens=num_patches,
            features={
                "image_size": self._image_size,
                "patch_size": self._patch_size,
                "num_patches": num_patches,
            },
            warnings=["Cohere vision encoder not yet integrated"],
        )
