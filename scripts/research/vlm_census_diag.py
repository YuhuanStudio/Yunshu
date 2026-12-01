"""Why a served VLM type cannot be built for the binding census: prints the config keys and the full traceback of the full-model build.

``vlm_census_diag.py TYPE...`` (CPU only; run on the M3 through ``scripts/dev/m3run --committed -- python scripts/research/vlm_census_diag.py ...``).
Exits nonzero when any type still fails, so a fixed type is visible."""

from __future__ import annotations

import sys
import traceback


def main(types: list[str]) -> int:
    if not types:
        print(__doc__)
        return 2
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    from tests.support import zeroadapt_binding_census as census
    from tests.support import zeroadapt_census

    bad = 0
    for t in types:
        print("=====", t, flush=True)
        try:
            _, cfg = zeroadapt_census.tiny_vlm_config(t)
            print(
                "tiny config keys:",
                sorted(cfg)[:24],
                "text keys:",
                sorted(cfg.get("text_config", {}))[:10],
                flush=True,
            )
        except Exception:  # noqa: BLE001
            traceback.print_exc(limit=-3)
        lm, why = census.full_model_language(t)
        if lm is None:
            bad += 1
            print("FAIL", why, flush=True)
        else:
            print("OK", type(lm).__name__, flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
