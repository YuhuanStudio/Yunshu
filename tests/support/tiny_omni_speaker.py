"""Small random Qwen3-Omni Talker + code2wav checkpoint for CPU byte parity."""

from dataclasses import asdict
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_vlm.models.qwen3_omni_moe.code2wav import Code2WavModel
from mlx_vlm.models.qwen3_omni_moe.config import ModelConfig
from mlx_vlm.models.qwen3_omni_moe.qwen3_omni_moe import Model
from mlx_vlm.models.qwen3_omni_moe.talker import Talker


def config():
    text = dict(
        num_hidden_layers=1,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_experts=2,
        num_experts_per_tok=1,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        moe_intermediate_size=16,
        rms_norm_eps=1e-6,
        vocab_size=64,
        num_key_value_heads=1,
        head_dim=8,
        rope_theta=10000,
        max_position_embeddings=256,
        rope_scaling={"type": "default", "mrope_section": [1, 1, 2]},
    )
    return ModelConfig.from_dict(
        dict(
            thinker_config=dict(
                text_config=text,
                image_token_id=40,
                audio_token_id=41,
                video_token_id=42,
            ),
            talker_config=dict(
                text_config=text,
                accept_hidden_layer=0,
                thinker_hidden_size=16,
                num_code_groups=2,
                speaker_id={"ethan": 50},
                codec_bos_id=51,
                codec_eos_token_id=52,
                codec_nothink_id=53,
                codec_pad_id=54,
                codec_think_bos_id=55,
                codec_think_eos_id=56,
                code_predictor_config=dict(
                    num_hidden_layers=1,
                    hidden_size=16,
                    intermediate_size=32,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=8,
                    vocab_size=64,
                    num_code_groups=2,
                    layer_types=["full_attention"],
                ),
            ),
            code2wav_config=dict(
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                decoder_dim=32,
                codebook_dim=16,
                codebook_size=64,
                num_quantizers=2,
                upsample_rates=[2],
                upsampling_ratios=[2],
            ),
            im_start_token_id=1,
            im_end_token_id=2,
            user_token_id=3,
            assistant_token_id=4,
            system_token_id=5,
            tts_bos_token_id=6,
            tts_eos_token_id=7,
            tts_pad_token_id=8,
        )
    )


class TinyOmni(Model):
    """The real speech modules and prompt builders; unused encoders are absent."""

    def __init__(self):
        nn.Module.__init__(self)
        self.config = config()
        self.has_talker = True
        self.embedding = nn.Embedding(64, 16)
        self.thinker = SimpleNamespace(
            language_model=SimpleNamespace(
                model=SimpleNamespace(embed_tokens=self.embedding),
            )
        )
        self.talker = Talker(self.config.talker_config)
        self.code2wav = Code2WavModel(self.config.code2wav_config)


def checkpoint(path):
    import json

    mx.random.seed(207)
    model = TinyOmni()
    weights = dict(tree_flatten(model.parameters()))
    mx.eval(weights)
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    (path / "config.json").write_text(json.dumps(asdict(model.config)))
    loaded = TinyOmni()
    loaded.load_weights(str(path / "model.safetensors"))
    return loaded
