"""LoRA key normalization and grammar-parameter parsing tests."""


class TestGrammarParameter:
    def test_parse_grammar_json_schema(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        grammar = {
            "type": "json",
            "schema": {"type": "object", "properties": {"name": {"type": "string"}}},
        }
        result = parse_response_format_or_400(None, grammar)
        assert isinstance(result, dict)
        assert result["type"] == "object"

    def test_parse_grammar_json_no_schema(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        grammar = {"type": "json"}
        result = parse_response_format_or_400(None, grammar)
        assert result == "json_object"

    def test_grammar_overrides_response_format(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        grammar = {"type": "json", "schema": {"type": "string"}}
        rf = {"type": "json_object"}
        result = parse_response_format_or_400(rf, grammar)
        # Grammar takes priority
        assert result == {"type": "string"}

    def test_no_grammar_no_response_format(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        result = parse_response_format_or_400(None, None)
        assert result is None


class TestNormalizeLoraKey:
    """Pure key-name normalization: MLX-LM and HuggingFace/PEFT adapter keys
    must both map to the same base-model module path (no silent drop)."""

    def test_mlx_format_lowercase(self):
        from yunshu_engine.round_driver.lora import normalize_lora_key

        path = "model.layers.0.self_attn.q_proj"
        assert normalize_lora_key(f"{path}.lora_a") == (path, "a")
        assert normalize_lora_key(f"{path}.lora_b") == (path, "b")

    def test_hf_peft_format_with_prefix_and_weight_suffix(self):
        from yunshu_engine.round_driver.lora import normalize_lora_key

        # PEFT: "base_model.model." wrapper + capital A/B + ".weight"
        path = "model.layers.0.self_attn.q_proj"
        assert normalize_lora_key(f"base_model.model.{path}.lora_A.weight") == (
            path,
            "a",
        )
        assert normalize_lora_key(f"base_model.model.{path}.lora_B.weight") == (
            path,
            "b",
        )

    def test_hf_peft_named_adapter_variant(self):
        from yunshu_engine.round_driver.lora import normalize_lora_key

        path = "model.layers.3.mlp.gate_proj"
        # PEFT with an explicit adapter name segment before ".weight"
        assert normalize_lora_key(f"base_model.model.{path}.lora_A.default.weight") == (
            path,
            "a",
        )

    def test_mlx_and_hf_map_to_same_path(self):
        from yunshu_engine.round_driver.lora import normalize_lora_key

        path = "model.layers.7.self_attn.v_proj"
        mlx = normalize_lora_key(f"{path}.lora_b")
        hf = normalize_lora_key(f"base_model.model.{path}.lora_B.weight")
        assert mlx == hf == (path, "b")

    def test_non_lora_key_returns_none(self):
        from yunshu_engine.round_driver.lora import normalize_lora_key

        assert normalize_lora_key("model.layers.0.self_attn.q_proj.weight") is None
        assert normalize_lora_key("model.embed_tokens.weight") is None
        assert normalize_lora_key("") is None

    def test_rename_roundtrip_is_identity_for_mlx(self):
        # The load-path rebuilds "<module>.lora_<ab>"; for MLX-format input it
        # must reproduce the original key byte-for-byte (no regression).
        from yunshu_engine.round_driver.lora import normalize_lora_key

        for key in (
            "model.layers.0.self_attn.q_proj.lora_a",
            "model.layers.2.mlp.down_proj.lora_b",
        ):
            mp, ab = normalize_lora_key(key)
            assert f"{mp}.lora_{ab}" == key
