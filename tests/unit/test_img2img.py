"""Tests for ImageGenEngine.generate() — unified text-to-image and img2img."""


class TestImageEditsEndpoint:
    """Test the images/edits and images/variations endpoints accept valid requests."""

    def test_edits_request_model(self):
        from yunshu_gateway.routers.images import ImageEditsRequest

        req = ImageEditsRequest(
            image="dGVzdA==",  # base64 of "test"
            prompt="make it red",
        )
        assert req.prompt == "make it red"
        assert req.model == "Z-Image-Turbo-mflux-4bit"

    def test_variations_request_model(self):
        from yunshu_gateway.routers.images import ImageVariationsRequest

        req = ImageVariationsRequest(
            image="dGVzdA==",
        )
        assert req.model == "Z-Image-Turbo-mflux-4bit"
        assert req.n == 1
