"""DeepSeek-OCR document preprocessing (the deepseek family's media preprocessor)."""

from typing import Any

from yunshu_engine.model_preprocessor import (
    ModelPreprocessor,
    PreprocessedInput,
    PreprocessorType,
)


class DeepSeekOCRPreprocessor(ModelPreprocessor):
    """Handles DeepSeek-OCR document preprocessing."""

    model_family = "deepseek_ocr"
    input_type = PreprocessorType.OCR

    def preprocess(self, raw_input: Any, **kwargs) -> PreprocessedInput:
        max_patches = kwargs.get("max_patches", 2048)
        return PreprocessedInput(
            input_type=PreprocessorType.OCR,
            model_family=self.model_family,
            token_ids=[],  # Placeholder: DeepSeek OCR encoder not yet integrated
            original_tokens=1,
            processed_tokens=max_patches,
            features={"max_patches": max_patches},
            warnings=["DeepSeek OCR encoder not yet integrated"],
        )
