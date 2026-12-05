"""Which architectures change their attention block binding when the probe's extra-stage rule is on?

``python -m tests.support.zeroadapt_binding_diff [spec ...]`` where a spec is an architecture, ``image:FAMILY`` (the image-census tiny VLM of that family) or
``dir:PATH`` (an existing checkpoint directory, e.g. a T1 tiny): for every census tiny (default: every mlx-vlm language-model type) load the
language model, ask ``attention_kind`` for every layer with the rule off (what the probe answered before) and on, and print one line per type
whose per-layer kinds differ: ``CHANGED type layers old->new reason``. Types that cannot be built or loaded print ``SKIP``."""

from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path


def kinds(layers, cfg, probe):
    return [
        probe.attention_kind(getattr(layer, "self_attn", None), cfg, i)
        for i, layer in enumerate(layers)
    ]


def main() -> int:
    import mlx.core as mx

    from tests.support import zeroadapt_census as census
    from yunshu_engine.arch.plan_probes import attention as probe

    mx.set_default_device(mx.cpu)
    from mlx_vlm import load

    from tests.support.zeroadapt_reference import _device_info_for_cpu

    _device_info_for_cpu(mx)
    types = sys.argv[1:] or census.vlm_types()
    real_extra = probe._extra_stages
    for t in types:
        out = Path(tempfile.mkdtemp(prefix="zeroadapt-bind-")) / t.replace(
            ":", "_"
        ).replace("/", "_")
        try:
            if t.startswith("dir:"):
                out = Path(t[4:])
                why = None
            elif t.startswith("image:"):
                from tests.support import zeroadapt_image_census as image

                out.mkdir(parents=True, exist_ok=True)
                image.FAMILIES[t[6:]](out)
                why = None
            else:
                why = census.build(t, out)
            if why is not None:
                print(f"SKIP {t} {why[:80]}", flush=True)
                continue
            model, _ = load(str(out))
            cfg = json.loads((out / "config.json").read_text())
            cfg = cfg.get("text_config") or cfg
            lm = model.language_model
            body = lm.model if hasattr(lm, "model") else lm
            layers = list(getattr(body, "layers", []))
            probe._extra_stages = lambda module: []
            before = kinds(layers, cfg, probe)
            probe._extra_stages = real_extra
            after = kinds(layers, cfg, probe)
        except Exception as exc:  # noqa: BLE001 - a type that cannot be loaded here is reported, not fatal
            print(f"SKIP {t} {exc!r:.80}", flush=True)
            probe._extra_stages = real_extra
            continue
        finally:
            probe._extra_stages = real_extra
        moved = [
            (b.kind, a.kind, a.unsupported)
            for b, a in zip(before, after, strict=True)
            if b.kind != a.kind
        ]
        if moved:
            c = Counter((b, a, r) for b, a, r in moved)
            for (b, a, r), n in c.items():
                print(f"CHANGED {t} {n}/{len(layers)} layers {b}->{a} {r}", flush=True)
        else:
            print(
                f"SAME {t} {Counter(k.kind for k in after).most_common(3)}", flush=True
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
