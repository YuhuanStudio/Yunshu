"""GLM-OCR document preprocessing (the glm family's media preprocessor)."""

from typing import Any

from yunshu_engine.model_preprocessor import (
    ModelPreprocessor,
    PreprocessedInput,
    PreprocessorType,
)


class GLMOCRPreprocessor(ModelPreprocessor):
    """Handles GLM-OCR document layout preprocessing.

    GLM-OCR processes document images with specific layout-aware
    token encoding for OCR tasks.
    """

    model_family = "glm_ocr"
    input_type = PreprocessorType.OCR

    def preprocess(self, raw_input: Any, **kwargs) -> PreprocessedInput:
        max_patches = kwargs.get("max_patches", 1024)
        num_patches = min(max_patches, 1024)

        return PreprocessedInput(
            input_type=PreprocessorType.OCR,
            model_family=self.model_family,
            token_ids=[],  # Placeholder: OCR layout encoder not yet integrated
            original_tokens=1,
            processed_tokens=num_patches,
            features={
                "max_patches": max_patches,
                "layout_aware": True,
            },
            warnings=["GLM-OCR layout encoder not yet integrated"],
        )
