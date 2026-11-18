"""InternVL image and video preprocessing (the internvl family's media preprocessors)."""

from typing import Any

from yunshu_engine.model_preprocessor import (
    ModelPreprocessor,
    PreprocessedInput,
    PreprocessorType,
)


class InternVLImagePreprocessor(ModelPreprocessor):
    """Handles InternVL-family image preprocessing.

    InternVL uses dynamic resolution with pixel shuffle and
    supports interleaved image-text inputs.
    """

    model_family = "internvl"
    input_type = PreprocessorType.IMAGE

    def __init__(
        self, image_size: int = 448, patch_size: int = 14, downsample_ratio: float = 0.5
    ) -> None:
        self._image_size = image_size
        self._patch_size = patch_size
        self._downsample_ratio = downsample_ratio

    def preprocess(self, raw_input: Any, **kwargs) -> PreprocessedInput:
        image_size = kwargs.get("image_size", self._image_size)
        patch_size = self._patch_size
        num_patches = (image_size // patch_size) ** 2
        # InternVL downsamples via pixel shuffle
        effective_patches = int(num_patches * self._downsample_ratio)

        return PreprocessedInput(
            input_type=PreprocessorType.IMAGE,
            model_family=self.model_family,
            token_ids=[],  # Placeholder: vision encoder not yet integrated
            original_tokens=1,
            processed_tokens=effective_patches,
            features={
                "image_size": image_size,
                "num_patches": num_patches,
                "downsample_ratio": self._downsample_ratio,
                "effective_patches": effective_patches,
            },
            warnings=["InternVL vision encoder not yet integrated"],
        )


class InternVLVideoPreprocessor(ModelPreprocessor):
    """Handles InternVL video frame preprocessing.

    InternVL processes video as temporal image sequences.
    """

    model_family = "internvl_video"
    input_type = PreprocessorType.VIDEO

    def __init__(
        self, num_frames: int = 8, image_size: int = 448, patch_size: int = 14
    ) -> None:
        self._num_frames = num_frames
        self._image_size = image_size
        self._patch_size = patch_size

    def preprocess(self, raw_input: Any, **kwargs) -> PreprocessedInput:
        num_frames = kwargs.get("num_frames", self._num_frames)
        image_size = kwargs.get("image_size", self._image_size)
        patch_size = self._patch_size

        patches_per_frame = (image_size // patch_size) ** 2
        total_tokens = num_frames * patches_per_frame

        return PreprocessedInput(
            input_type=PreprocessorType.VIDEO,
            model_family=self.model_family,
            token_ids=[],  # Placeholder: video encoder not yet integrated
            original_tokens=num_frames,
            processed_tokens=total_tokens,
            features={
                "num_frames": num_frames,
                "image_size": image_size,
                "patches_per_frame": patches_per_frame,
                "total_tokens": total_tokens,
            },
            warnings=["InternVL video encoder not yet integrated"],
        )
