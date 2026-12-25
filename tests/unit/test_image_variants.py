"""Tests for image variation and edit endpoints."""


class TestImageVariationsRequest:
    def test_defaults(self):
        from yunshu_gateway.routers.images import ImageVariationsRequest

        req = ImageVariationsRequest(image="dGVzdA==")
        assert req.model == "Z-Image-Turbo-mflux-4bit"
        assert req.n == 1
        assert req.num_inference_steps == 4

    def test_with_params(self):
        from yunshu_gateway.routers.images import ImageVariationsRequest

        req = ImageVariationsRequest(
            image="dGVzdA==",
            n=3,
            size="512x512",
            seed=42,
        )
        assert req.n == 3
        assert req.seed == 42


class TestImageEditsRequest:
    def test_requires_prompt(self):
        from yunshu_gateway.routers.images import ImageEditsRequest

        req = ImageEditsRequest(image="dGVzdA==", prompt="make it blue")
        assert req.prompt == "make it blue"

    def test_defaults(self):
        from yunshu_gateway.routers.images import ImageEditsRequest

        req = ImageEditsRequest(image="dGVzdA==", prompt="edit")
        assert req.model == "Z-Image-Turbo-mflux-4bit"
        assert req.n == 1
        assert req.denoise_strength == 0.6

    def test_denoise_strength_custom(self):
        from yunshu_gateway.routers.images import ImageEditsRequest

        req = ImageEditsRequest(image="dGVzdA==", prompt="edit", denoise_strength=0.3)
        assert req.denoise_strength == 0.3


class TestImageSizeValidation:
    def test_valid_size_1024x1024(self):
        from yunshu_gateway.routers.images import ImageGenerateRequest

        req = ImageGenerateRequest(prompt="test", size="1024x1024")
        assert req.size == "1024x1024"

    def test_valid_size_512x512(self):
        from yunshu_gateway.routers.images import ImageGenerateRequest

        req = ImageGenerateRequest(prompt="test", size="512x512")
        assert req.size == "512x512"

    def test_valid_size_256x256(self):
        from yunshu_gateway.routers.images import ImageGenerateRequest

        req = ImageGenerateRequest(prompt="test", size="256x256")
        assert req.size == "256x256"

    def test_valid_size_64x64(self):
        from yunshu_gateway.routers.images import ImageGenerateRequest

        req = ImageGenerateRequest(prompt="test", size="64x64")
        assert req.size == "64x64"
