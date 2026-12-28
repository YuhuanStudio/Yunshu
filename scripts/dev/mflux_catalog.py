"""Read mflux's registry without importing MLX; reproduce the complete picture-model table.

Public HF metadata is fetched with urllib, without tokens or the user's HF cache. --refresh
records only metadata, never weights or gated files. Otherwise generation is fully offline.
Example: python scripts/dev/mflux_catalog.py --baseline MFLUX_024 --main MFLUX_MAIN --refresh
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import datetime
import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/guides/MFLUX_MODELS.json"
GUIDE = ROOT / "docs/guides/MFLUX_MODELS.md"
HELPERS = {
    "depth_pro": "apple/DepthPro",
    "hed": "lllyasviel/Annotators",
    "openpose": "lllyasviel/Annotators",
    "fibo_vlm": "briaai/FIBO-vlm",
}
# What integrating this family needs in addition to the shared native-call layer.
FEATURES = {
    "anima": ("text; adapters", "none for text; optional PiD decoder must stay opt-in"),
    "boogu": ("text; adapters", "none for text; keep distilled defaults"),
    "depth_pro": (
        "depth map",
        "preprocessor API + weight conversion; separate research agreement",
    ),
    "dreamlite": (
        "text; instruction edit (one reference); adapters",
        "edit-specific image guidance; non-commercial weights",
    ),
    "ernie_image": (
        "text; img2img; adapters",
        "prompt expansion is optional; separate encoder stage",
    ),
    "fibo": (
        "text; edit; references; mask; transparent (RMBG)",
        "JSON-caption contract, FIBO VLM, variant-specific edit/mask arguments",
    ),
    "fibo2": (
        "text; edit; references; mask",
        "JSON-caption contract and variant-specific image conditioning",
    ),
    "fibo_vlm": (
        "prompt expansion / captioning",
        "not a picture generator; connect rewrite service and its licence",
    ),
    "flux": (
        "text; edit; reference (Redux); inpaint; outpaint; control; depth; upscale",
        "distinct variant declarations; branch/redux weights; fill canvas/mask preparation",
    ),
    "flux2": (
        "text; edit; multiple references; adapters",
        "declared 4B distilled; other variants need declarations and their own licences",
    ),
    "flux3": (
        "text; edit; up to 10 references; bounding boxes",
        "layout argument contract and checkpoint agreement",
    ),
    "hed": (
        "soft edge control map",
        "preprocessor API; check separate weight licence (not the Apache code licence)",
    ),
    "ideogram4": (
        "text; typography",
        "JSON-caption contract and FP8 weights; checkpoint agreement",
    ),
    "ideogram4_6": (
        "text; edit; references; typography",
        "new in main; requires mflux upgrade + agreement + declaration",
    ),
    "iris": (
        "text; adapters",
        "pixel-space output, no VAE; declaration and different preview decoder needed",
    ),
    "kandinsky_imagesr": (
        "enhance; upscale 1x/2x/4x",
        "new in main; mflux upgrade; tiled upscaler argument contract",
    ),
    "krea2": (
        "text; img2img; depth control; adapters",
        "depth-map generation/branch loading; community licence agreement",
    ),
    "lens": (
        "text",
        "GPT-OSS encoder + mixed NVFP4 packing; original components have separate licences",
    ),
    "ming_image": (
        "text; typography; transparent",
        "declared; source has unused vision weights; mixed TE quantization remains explicit",
    ),
    "moss_image": (
        "text; adapters",
        "none for text; add declaration and tiny parity fixture",
    ),
    "openpose": (
        "body pose control map",
        "preprocessor API and original weight licence review",
    ),
    "qwen": (
        "text; instruction edit; multiple references; adapters",
        "declared Edit-2511; prompt/vision embeddings and zero_cond_t belong to upstream",
    ),
    "qwen21": (
        "text; edit; 10 references; mask / automatic mask; transparent; control; adapters; prompt enhancement",
        "existing driver declared; preview decoder; research licence agreement",
    ),
    "seedvr2": (
        "upscale",
        "declared prompt-free one-step API; temporary upload paths; preserve aspect ratio",
    ),
    "sensenova": (
        "text",
        "native text conditioning declaration and request contract",
    ),
    "z_image": (
        "text; img2img; control; adapters",
        "existing driver declared; the layer adds masked inpainting; keep server defaults and ControlNet hints",
    ),
}


def literal_registry(root: Path, relative: str, assignment: str) -> dict:
    tree = ast.parse((root / relative).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", "") == assignment for t in node.targets
        ):
            if assignment != "AVAILABLE_MODELS":
                return ast.literal_eval(node.value)
            return {
                ast.literal_eval(k): {
                    kw.arg: ast.literal_eval(kw.value) for kw in v.keywords
                }
                for k, v in zip(node.value.keys, node.value.values, strict=True)
            }
    raise ValueError(f"no {assignment} in {relative}")


def family_of(key: str) -> str:
    for prefix, family in [
        ("dev", "flux"),
        ("schnell", "flux"),
        ("krea-dev", "flux"),
        ("qwen-image-2.1", "qwen21"),
        ("qwen-image", "qwen"),
        ("krea", "krea2"),
        ("fibo2", "fibo2"),
        ("fibo", "fibo"),
        ("flux2", "flux2"),
        ("flux3", "flux3"),
        ("ideogram-4.6", "ideogram4_6"),
        ("ideogram", "ideogram4"),
        ("ming", "ming_image"),
        ("moss", "moss_image"),
        ("boogu", "boogu"),
        ("ernie", "ernie_image"),
        ("kandinsky", "kandinsky_imagesr"),
        ("z-image", "z_image"),
        ("sensenova", "sensenova"),
    ]:
        if key.startswith(prefix):
            return family
    return key.split("-")[0]


def public_metadata(repo: str) -> dict:
    try:
        with urllib.request.urlopen(
            f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=40
        ) as response:
            raw = json.load(response)
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"error": str(exc)}
    card = raw.get("cardData") or {}
    return {
        "revision": raw.get("sha"),
        "gated": raw.get("gated"),
        "downloads": raw.get("downloads"),
        "license": {k: v for k, v in card.items() if k.startswith("license")},
        "files": {f["rfilename"]: f.get("size", 0) for f in raw.get("siblings", [])},
    }


def snapshot(root: Path) -> dict:
    configs = literal_registry(
        root, "src/mflux/models/common/config/model_config.py", "AVAILABLE_MODELS"
    )
    steps = literal_registry(
        root, "src/mflux/cli/defaults/defaults.py", "MODEL_INFERENCE_STEPS"
    )
    families = sorted(
        p.name
        for p in (root / "src/mflux/models").iterdir()
        if p.is_dir() and p.name not in {"common", "common_models", "__pycache__"}
    )
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    interfaces = []
    for path in sorted((root / "src/mflux/models").glob("*/variants/**/*.py")):
        for cls in ast.parse(path.read_text()).body:
            if not isinstance(cls, ast.ClassDef):
                continue
            for method in cls.body:
                if (
                    isinstance(method, ast.FunctionDef)
                    and method.name == "generate_image"
                ):
                    interfaces.append(
                        {
                            "family": path.relative_to(root / "src/mflux/models").parts[
                                0
                            ],
                            "class": cls.name,
                            "file": str(path.relative_to(root)),
                            "line": method.lineno,
                            "parameters": [
                                a.arg
                                for a in method.args.args + method.args.kwonlyargs
                                if a.arg != "self"
                            ],
                        }
                    )
    return {
        "revision": revision,
        "families": families,
        "configs": configs,
        "steps": steps,
        "generate_interfaces": interfaces,
    }


def licence(repo: str, meta: dict) -> tuple[str, str, bool]:
    card = meta.get("license") or {}
    tag, name = card.get("license", "unspecified"), card.get("license_name", "")
    label = f"{tag}: {name}" if name else tag
    agreement = bool(meta.get("gated"))
    if tag == "apache-2.0":
        text = "commercial use; retain licence/notices; patent terms"
    elif tag == "mit":
        text = "commercial use; retain copyright and licence"
    elif tag.startswith("cc-by-nc") or "bria-fibo" in name:
        text = "attribution; non-commercial; separate commercial permission"
    elif name == "qwen-research":
        text, agreement = "research/evaluation only; separate commercial licence", True
    elif "non-commercial" in name:
        text, agreement = "custom non-commercial terms; read full agreement", True
    elif name == "flux-kommunity-license":
        text, agreement = (
            "custom community and acceptable-use terms; read full agreement",
            True,
        )
    elif "krea-2" in name:
        text, agreement = "custom community licence and acceptable-use policy", True
    elif tag == "apple-amlr":
        text, agreement = "non-commercial scientific research only", True
    elif repo == "Comfy-Org/Lens":
        text = "repack card: Microsoft Lens MIT; GPT-OSS and FLUX.2 VAE Apache-2.0"
    else:
        text = "weight terms not established by metadata; inspect original licence before use"
    files = meta.get("files", {})
    available = [
        name for name in files if Path(name).name.lower().startswith("license")
    ]
    link = card.get("license_link") or (
        sorted(available, key=lambda name: (name.count("/"), len(name)))[0]
        if available
        else "README.md"
    )
    if not link.startswith("https://"):
        link = f"https://huggingface.co/{repo}/blob/{meta.get('revision') or 'main'}/{link}"
    return f"[{label}]({link})", text, agreement


def size_for(item: dict, bits: int, models: dict) -> tuple[str, float]:
    stem = item.get("mflux_repo_stem")
    quant = f"mflux-community/{stem}-mflux-q{bits}" if stem else ""
    meta = models.get(quant, {})
    if meta.get("files"):
        value = sum(meta["files"].values())
        return (
            f"{value / 1e9:.2f} GB ([published]({f'https://huggingface.co/{quant}'}), {value:,} B)",
            value / 1e9,
        )
    original = models.get(item["model_name"], {}).get("files", {})
    weights = sum(
        size
        for name, size in original.items()
        if name.endswith((".safetensors", ".bin", ".pth", ".pt"))
    )
    if item["model_name"] == "numz/SeedVR2_comfyUI":
        filename = (
            "seedvr2_ema_7b_fp16.safetensors"
            if "7b" in item["aliases"][0]
            else "seedvr2_ema_3b_fp16.safetensors"
        )
        weights = original.get(filename, 0) + original.get(
            "ema_vae_fp16.safetensors", 0
        )
    if not weights:
        return "unknown (not zero)", 0
    # Planning approximation only: assume source tensors are FP16, add scale/header/unquantized-leaf allowance.
    value = weights * bits / 16 * 1.15 / 1e9
    return f"≈{value:.2f} GB (estimate; no verified published copy)", value


def render(data: dict) -> str:
    base, main, models = data["baseline"], data["main"], data["models"]
    lines = [
        "# Picture models in mflux",
        "",
        f"Metadata snapshot: {data['captured_at']}. Downloads are Hugging Face's reported recent download count, **not users or quality**.",
        "",
        f"Source-only baseline: mflux 0.24.0 at [`{base['revision'][:10]}`](https://github.com/mflux-community/mflux/tree/{base['revision']}); main at [`{main['revision'][:10]}`](https://github.com/mflux-community/mflux/tree/{main['revision']}). The runtime extra is still pinned below 0.25. This compares retained source checkouts; an optional package can be absent from a runtime.",
        "",
        f"There are {len(base['families'])} model directories in that baseline and {len(main['families'])} in main, including four preprocessors/caption helpers. Every directory and all {len(main['configs'])} registered variants are below. Main adds Ideogram 4.6 and Kandinsky ImageSR (two variants). READY-S143's earlier command-family count used a different surface; directories here are exhaustive.",
        "",
        "Sizes are decimal GB. **Published** sizes sum all files of that exact snapshot, including tokenizers/configs. **≈ Estimates** assume FP16 source weights, multiply by bits/16 and 1.15 for scales/unquantized leaves. They include bundled parts/duplicate variants when source files cannot be separated, and can overestimate; they are not a converted checkpoint size or a promise of quality. Ming 4-bit DiT specifically damages typography according to upstream; quantization never turns on by itself.",
        "",
        "Memory values below are **unmeasured planning estimates**, computed separately as each 4/8-bit disk estimate plus 5 GB workspace. Model-only residency can be smaller or larger because files may contain unused weights and some layers run in wider precision. Cold conversion can need the original weights in memory; resolution, references and encoder/decoder temporaries can exceed this allowance. A GPU queue declaration must use an actual peak plus 5 GB once measured, not these table estimates. No latency or peak-memory claim is made here.",
        "",
        "## Every family",
        "",
        "| Family | In 0.24 / main | What upstream can do | Needed beyond the shared layer |",
        "|---|---|---|---|",
    ]
    for family in main["families"]:
        features, needs = FEATURES[family]
        source = f"https://github.com/mflux-community/mflux/tree/{main['revision']}/src/mflux/models/{family}"
        lines.append(
            f"| [{family}]({source}) | {'yes' if family in base['families'] else 'no'} / yes | {features} | {needs} |"
        )
    lines += [
        "",
        "## Every registered variant",
        "",
        "`the user must accept it` marks a HF gate **or** a separate custom agreement; converted community copies do not remove original conditions. No account was used, no gate accepted. Licence descriptions are short summaries; follow the linked text. Custom terms that metadata does not establish remain unknown.",
        "",
        "Steps come from each revision's `cli/defaults/defaults.py:MODEL_INFERENCE_STEPS` (SeedVR2's fixed single step comes from its generate method). Yunshu preserves its existing Z-Image defaults (Turbo 4 / base 28), rather than silently adopting the CLI's 9 / 50.",
        "",
        "| Family / variant | 4 bit on disk | 8 bit on disk | Memory plan, 4 / 8 GB | CLI steps | Licence tag and text | Gate / agreement | Downloads of original |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, item in main["configs"].items():
        repo, meta = item["model_name"], models.get(item["model_name"], {})
        tag, text, agree = licence(repo, meta)
        four, f = size_for(item, 4, models)
        eight, e = size_for(item, 8, models)
        steps = main["steps"].get(
            key, 1 if key.startswith("seedvr2") else "25 (CLI fallback)"
        )
        extras = [
            item[x]
            for x in ["controlnet_model", "custom_transformer_model"]
            if item.get(x)
        ]
        if extras:
            text += "; additional weights: " + ", ".join(
                f"[{r}](https://huggingface.co/{r})" for r in extras
            )
        lines.append(
            f"| {family_of(key)} / [`{key}`](https://huggingface.co/{repo}) | {four} | {eight} | ≈{f + 5:.1f} / {e + 5:.1f}"
            + f" | {steps} | {tag}; {text} | {'**the user must accept it**' if agree else 'ungated; no separate agreement found'} | {meta.get('downloads', 'unknown')} |"
        )
    lines += [
        "",
        "Control variants' base sizes exclude their separately linked branch, and Redux/try-on require the base pipeline too. The machine-readable snapshot lists every branch's exact files and licence metadata, so an auxiliary 1 GB repository must never be mistaken for a complete pipeline.",
        "",
        "## Helpers outside the registry",
        "",
        "| Family | Original weights | Download / memory | Licence tag and text | Acceptance | Downloads |",
        "|---|---|---|---|---|---|",
    ]
    for family, repo in HELPERS.items():
        meta = models.get(repo, {})
        files = meta.get("files", {})
        tag, text, agree = licence(repo, meta)
        weight = {
            "hed": "ControlNetHED.pth",
            "openpose": "body_pose_model.pth",
            "depth_pro": "depth_pro.pt",
        }.get(family)
        size = (
            files.get(weight, 0)
            if weight
            else sum(v for k, v in files.items() if k.endswith(".safetensors"))
        )
        lines.append(
            f"| {family} | [{repo}](https://huggingface.co/{repo}) {weight or ''} | {size:,} B original; 4/8-bit not provided by this integration; peak unknown | {tag}; {text} | {'**the user must accept it**' if agree else 'weight licence review required' if family in {'hed', 'openpose', 'fibo_vlm'} else 'ungated'} | {meta.get('downloads', 'unknown')} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--main", type=Path)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.refresh:
        if not args.baseline or not args.main:
            parser.error("--refresh needs --baseline and --main source checkouts")
        base, upstream = snapshot(args.baseline), snapshot(args.main)
        repos = set(HELPERS.values())
        for item in upstream["configs"].values():
            repos.update(
                item[k]
                for k in ("model_name", "controlnet_model", "custom_transformer_model")
                if item.get(k)
            )
            if item.get("mflux_repo_stem"):
                repos.update(
                    f"mflux-community/{item['mflux_repo_stem']}-mflux-q{b}"
                    for b in [4, 8]
                )
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            models = dict(
                zip(
                    sorted(repos), pool.map(public_metadata, sorted(repos)), strict=True
                )
            )
        data = {
            "captured_at": datetime.datetime.now(datetime.UTC).isoformat(),
            "baseline": base,
            "main": upstream,
            "models": models,
        }
        EVIDENCE.write_text(json.dumps(data, indent=2) + "\n")
    else:
        data = json.loads(EVIDENCE.read_text())
    rendered = render(data)
    if args.check:
        if GUIDE.read_text() != rendered:
            raise SystemExit(
                "MFLUX_MODELS.md differs; run scripts/dev/mflux_catalog.py"
            )
    else:
        GUIDE.write_text(rendered)


if __name__ == "__main__":
    main()
