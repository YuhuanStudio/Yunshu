"""Every interface of the installed mflux, and where Yunshu offers it (B-582).

The interfaces are read from mflux's source without importing it: the console commands of its ``entry_points.txt``,
the options each command's parser takes, and the parameters of ``__init__`` / ``generate_image`` / ``rewrite_prompt``
of every model class. Each name belongs to one capability (``CAPABILITY``); what Yunshu does with a capability is said
per family (``OFFERED``, ``REFUSED``), else it is still to do. ``mflux_surface.tsv`` beside this file is the result,
one row per interface; ``tests/unit/test_mflux_surface.py`` fails when an upgrade of mflux brings a name without a
capability or when the file is out of date.

    python scripts/dev/mflux_surface.py [--write]
"""

from __future__ import annotations

import ast
import collections
import importlib.util
import sys
from pathlib import Path

TABLE = Path(__file__).with_suffix(".tsv")
HEADER = (
    "family",
    "interface",
    "name",
    "capability",
    "status",
    "where_or_reason",
    "proof",
)

#: capability -> (what it does, the option / parameter names that mean it)
_GROUPS: dict[str, tuple[str, str]] = {
    "prompt": ("the text", "prompt"),
    "prompt_file": ("the prompt read from a file", "prompt_file"),
    "negative_prompt": ("what to keep out", "negative_prompt"),
    "guidance": (
        "classifier-free guidance",
        "guidance cfg_end uncond_skip_layers image_guidance",
    ),
    "steps": ("denoising steps", "steps num_inference_steps"),
    "seed": ("the random seed", "seed"),
    "count": ("several pictures from several seeds", "auto_seeds"),
    "size": ("width and height", "width height resolution output_resolution"),
    "scheduler": ("the sigma schedule", "scheduler conditioning_sigma"),
    "strength": (
        "picture to picture",
        "image_path image image_strength strength input_image_path",
    ),
    "references": (
        "reference images",
        "image_paths images reference_image left_image_path right_image_path",
    ),
    "references_redux": (
        "image variations with per-image strength",
        "redux_image_paths redux_image_strengths",
    ),
    "mask": ("inpainting with a mask", "mask_image mask_path masked_image_path"),
    "auto_mask": ("a mask from words", "auto_mask"),
    "outpaint": ("extending the canvas", "padding softness"),
    "upscale_softness": ("source pre-downsampling for upscaling", ""),
    "control": (
        "a control image and its strength",
        "controlnet_image_path controlnet_strength control controls",
    ),
    "control_weights": ("which ControlNet", "controlnet_path"),
    "control_output": ("saving the computed control map", "controlnet_save_canny"),
    "depth": ("a depth map", "depth_image_path save_depth_map"),
    "lora": ("adapters and their scales", "lora lora_paths lora_scales lora_style"),
    "lora_bake": ("adapters fused into the weights", "bake_lora"),
    "step_cache": (
        "skipping steps (lossy)",
        "teacache_ratio use_step_cache step_cache_threshold step_cache_ratio",
    ),
    "kv_cache": ("reference attention cache", "use_kv_cache"),
    "vae_tiling": ("decoding in tiles", "vae_tiling vae_tile_size"),
    "precision": ("compute precision", "compute_precision float32 vae_full_precision"),
    "small_parts": (
        "smaller decoder or text encoder (lossy)",
        "small_decoder small_text_encoder text_encoder_quantize",
    ),
    "prompt_enhance": (
        "a model rewrites the prompt",
        "enhance_prompt expand_prompt instruction instructions max_tokens temperature top_p",
    ),
    "verify": ("a model checks the picture and retries", "verify verify_retries"),
    "captions": (
        "structured or rendered text",
        "strict_caption_validation warn_on_caption_issues text_images render_text_images",
    ),
    "alpha": ("transparency of the output", "flatten_alpha matte_output"),
    "pixel_decode": ("the pixel-space decoder (PiD)", "pid_decode pid_degrade_sigma"),
    "concept": (
        "concept attention heatmaps",
        "concept heatmap_layer_indices heatmap_timesteps",
    ),
    "try_on": ("virtual try-on inputs", "person_image person_mask garment_image"),
    "preset": ("a named set of settings", "preset"),
    "model": (
        "which weights",
        "model model_path path base_model model_config encoder_path model_reference base_path",
    ),
    "quantize": ("quantization at load", "quantize"),
    "memory": ("memory limits", "low_ram mlx_cache_limit_gb"),
    "model_stream": (
        "read model layers and adapters from SSD",
        "ssd_stream stream_lora",
    ),
    "battery": ("stopping on battery power", "battery_percentage_stop_limit"),
    "output": ("where the file goes", "output dir format save_full_image"),
    "metadata": (
        "settings saved in and read from the picture",
        "metadata no_metadata config_from_metadata",
    ),
    "snapback": (
        "keep what an edit did not change",
        "snapback no_snapback",
    ),
    "preview": ("pictures of the steps", "stepwise_image_output_dir"),
    "tooling": (
        "mflux's own command line",
        "command fix print update check hf_symlink config resume dry_run paths i s r make_conf json",
    ),
}
CAPABILITY = {
    name: cap for cap, (_, names) in _GROUPS.items() for name in names.split()
}
_FAMILY_CAPABILITY = {("seedvr2", "softness"): "upscale_softness"}

#: the short options that have no long spelling in mflux
_SHORT = {"q": "quantize", "m": "model", "B": "base_model", "C": "config_from_metadata"}

#: capability -> the reason it is not offered, whatever the family
REFUSED = {
    "output": "the reply carries the picture (b64_json or url); a server does not write to a path a caller names",
    "prompt_file": "the request carries the prompt; a server does not read a path a caller names",
    "tooling": "options of mflux's own commands (completions, checks, library, conversion, training)",
    "memory": "the engine's memory ledger and the picture layer's cache limit do this for every model",
}
#: whole commands that are not generation
REFUSED_COMMANDS = {
    "mflux-train": "training is its own later line",
    "mflux-save": "conversion and release tooling; Yunshu has its own (yunshu pull / convert)",
    "mflux-save-depth": "conversion tooling",
    "mflux-completions": "shell completion of mflux's commands",
    "mflux-check": "diagnoses an mflux checkpoint from mflux's command line",
    "mflux-info": "prints the metadata of a file on mflux's command line",
    "mflux-lora-library": "lists folders of mflux's own LoRA library; Yunshu looks in the models directory",
    "mflux-capabilities": "prints mflux's model list; Yunshu serves its own capability list (to do with the shared layer)",
}
REFUSED_METHODS = {"save_model": "conversion tooling"}

#: one option refused whatever the family, where its capability is offered somewhere else
REFUSED_NAMES = {
    "config_from_metadata": "the request carries the settings; a server does not read a settings file a caller names",
}

_IMAGE_TESTS = (
    "tests/unit/test_images_multipart.py, READY-108-shots/mflux-routes/1-text"
)
_QWEN_PARITY = "READY-108-shots/qwen-parity-int8off: the pixels of mflux's own call"
_QWEN_TEXT = "picture READY-108-shots/qwen-turbo-first/1-text"

#: family -> capability -> (where Yunshu offers it, proof). ``HTTP:`` names a request field, checked by the test. A
#: cell is here only with a test or a picture that was looked at and accepted; built but not yet seen is in ``PENDING``.
OFFERED: dict[str, dict[str, tuple[str, str]]] = {
    "z_image": {
        "strength": (
            "HTTP:denoise_strength (images.py:663, :898)",
            "tests/unit/test_mflux_layer.py",
        ),
        "prompt": ("HTTP:prompt (images.py:188)", _IMAGE_TESTS),
        "seed": ("HTTP:seed (images.py:212)", _IMAGE_TESTS),
        "size": ("HTTP:size (images.py:191)", _IMAGE_TESTS),
        "steps": ("HTTP:num_inference_steps (images.py:209)", _IMAGE_TESTS),
        "count": ("HTTP:n (images.py:190)", "tests/unit/test_images_multipart.py"),
        "model": ("HTTP:model (images.py:189)", _IMAGE_TESTS),
        "mask": (
            "HTTP:mask (images.py:910)",
            "picture READY-108-shots/mflux-routes/3-mask",
        ),
        "preview": (
            "HTTP:stream, HTTP:partial_images, HTTP:preview_interval (images.py:196-197, :213, :394)",
            "tests/unit/test_image_engine.py",
        ),
        "control": (
            "HTTP:control_image, HTTP:control_scale (images.py:222-223)",
            "picture READY-108-shots/mflux-routes/4-controlnet",
        ),
        "control_weights": (
            "*controlnet*.safetensors in the models directory",
            "picture READY-108-shots/mflux-routes/4-controlnet",
        ),
        "lora": (
            "<lora:name:scale> in the prompt, found in the models directory",
            "picture READY-108-shots/mflux-routes/5-lora-on",
        ),
        "metadata": (
            "HTTP:embed_metadata (images.py:230, :663, :904), YUNSHU_IMAGE_METADATA",
            "tests/unit/test_image_metadata.py",
        ),
    },
    "qwen21": {
        "prompt_enhance": (
            "HTTP:enhance_prompt (opt-in; not with control_image)",
            "tests/unit/test_qwen21_picture_features.py, tests/unit/test_mflux_family_routes.py",
        ),
        "preview": (
            "HTTP:stream, HTTP:partial_images, HTTP:preview_interval",
            "tests/unit/test_qwen21_picture_features.py",
        ),
        "strength": (
            "HTTP:denoise_strength (images.py:898)",
            "tests/unit/test_mflux_layer_qwen.py",
        ),
        "negative_prompt": (
            "HTTP:negative_prompt (not Turbo) (images.py:226)",
            _QWEN_PARITY,
        ),
        "guidance": ("HTTP:guidance_scale (not Turbo) (images.py:227)", _QWEN_PARITY),
        "mask": ("HTTP:mask (images.py:910)", _QWEN_PARITY),
        "control": (
            "HTTP:control_image, HTTP:control_scale (images.py:222-223)",
            _QWEN_PARITY,
        ),
        "control_weights": (
            "Qwen*ControlNet*.safetensors in the models directory",
            _QWEN_PARITY,
        ),
        "lora": (
            "<lora:name:scale> in the prompt, found in the models directory",
            _QWEN_PARITY,
        ),
        "prompt": ("HTTP:prompt (images.py:188)", _QWEN_TEXT),
        "seed": ("HTTP:seed (images.py:212)", _QWEN_TEXT),
        "size": ("HTTP:size (images.py:191)", _QWEN_TEXT),
        "steps": ("HTTP:num_inference_steps (images.py:209)", _QWEN_TEXT),
        "model": ("HTTP:model (images.py:189)", _QWEN_TEXT),
        "count": ("HTTP:n (images.py:190)", "tests/unit/test_images_route_qwen21.py"),
        "references": (
            "HTTP:image, HTTP:images (images.py:905)",
            "tests/unit/test_images_route_qwen21.py",
        ),
        "alpha": (
            "HTTP:background (images.py:221)",
            "tests/unit/test_qwen21_image_engine.py",
        ),
        "metadata": (
            "HTTP:embed_metadata (images.py:230, :663, :904), YUNSHU_IMAGE_METADATA",
            "tests/unit/test_image_metadata.py",
        ),
    },
}
for _family, _fields in {
    "flux2": {
        "prompt": "prompt",
        "seed": "seed",
        "size": "size",
        "steps": "num_inference_steps",
        "references": "image,images",
        "model": "model",
        "count": "n",
        "metadata": "embed_metadata",
    },
    "seedvr2": {
        "seed": "seed",
        "size": "size",
        "strength": "image",
        "model": "model",
        "count": "n",
        "metadata": "embed_metadata",
        "upscale_softness": "softness",
    },
    "qwen": {
        "prompt": "prompt",
        "seed": "seed",
        "size": "size",
        "steps": "num_inference_steps",
        "references": "image,images",
        "guidance": "guidance_scale",
        "negative_prompt": "negative_prompt",
        "model": "model",
        "count": "n",
        "metadata": "embed_metadata",
    },
    "ming_image": {
        "prompt": "prompt",
        "seed": "seed",
        "size": "size",
        "steps": "num_inference_steps",
        "guidance": "guidance_scale",
        "alpha": "background",
        "model": "model",
        "count": "n",
        "metadata": "embed_metadata",
    },
}.items():
    OFFERED[_family] = {
        cap: (
            ", ".join(f"HTTP:{name}" for name in fields.split(","))
            + " (declared variant only; real-weight validation pending)",
            "tests/unit/test_mflux_native_tiny.py, tests/unit/test_mflux_family_routes.py",
        )
        for cap, fields in _fields.items()
    }
#: family -> capabilities that are wired but whose picture has not been accepted
PENDING: dict[str, tuple[str, ...]] = {}

#: the families a person can serve today; the guide's table is about these (the others are model support, not interface)
SERVED = ("z_image", "qwen21", "flux2", "seedvr2", "qwen", "ming_image")
#: which of them a capability belongs to, in the guide's words
_FAMILY_WORD = {
    "z_image": "Z-Image-Turbo",
    "qwen21": "Qwen-Image-2.1",
    "flux2": "Klein 4B",
    "seedvr2": "SeedVR2-3B",
    "qwen": "Qwen-Image-Edit-2511",
    "ming_image": "Ming",
}

#: capability -> what it is, in the words of somebody at home (``frontend/docs/guides/pictures.mdx``)
USER_WORDS: dict[str, str] = {
    "prompt": "what to draw",
    "prompt_file": "the text read from a file",
    "negative_prompt": "what to keep out of the picture",
    "guidance": "how strongly the text is followed",
    "steps": "how many passes (quality against time)",
    "seed": "the same picture again",
    "count": "several pictures at once",
    "size": "the picture's width and height",
    "scheduler": "the noise schedule",
    "strength": "how far the result moves from a picture you send",
    "references": "pictures an edit works from",
    "references_redux": "several pictures mixed, each with its own weight",
    "mask": "change only part of the picture",
    "snapback": "put the source back where an edit changed nothing",
    "auto_mask": "pick the area from words instead of drawing a mask",
    "outpaint": "carry the picture past its edges",
    "upscale_softness": "smooth the source before upscaling it",
    "control": "a sketch, edge or depth map that shapes the composition",
    "control_weights": "which control file to use",
    "control_output": "save the computed edge or depth map",
    "depth": "a depth map",
    "lora": "a style or character add-on",
    "lora_bake": "fuse an add-on into the weights",
    "step_cache": "skip passes for speed (loses detail)",
    "kv_cache": "reuse attention between passes",
    "vae_tiling": "make a big picture in pieces",
    "precision": "the arithmetic precision",
    "small_parts": "a smaller decoder or text encoder (loses detail)",
    "prompt_enhance": "a model rewrites your text first",
    "verify": "a model checks the picture and tries again",
    "captions": "text drawn inside the picture",
    "alpha": "a transparent background",
    "pixel_decode": "the pixel-space decoder",
    "concept": "heatmaps of what the model looked at",
    "try_on": "trying clothes on a photo of you",
    "preset": "a named set of settings",
    "model": "which model file",
    "quantize": "shrink the model's weights as it loads",
    "memory": "a limit on memory",
    "model_stream": "read the model's layers from the SSD as it runs",
    "battery": "stop making pictures when the battery runs low",
    "output": "write the picture to a file you name",
    "metadata": "the settings saved inside the picture",
    "preview": "pictures of the halfway steps",
    "tooling": "mflux's own command-line tools",
}

#: capability -> the answer for somebody at home. A cell here wins over what ``OFFERED``/``REFUSED`` compute, because
#: the guide says what a person can do, not which request field carries it.
WITH_US: dict[str, str] = {
    "prompt": "yes — `prompt`",
    "steps": "yes — `num_inference_steps`: Z-Image Turbo 4, Qwen-Image-2.1 40/Turbo 8, Klein 4, Edit-2511 20, Ming 12; SeedVR2 is fixed at 1",
    "seed": "yes — `seed`",
    "count": "yes — `n`, up to 10",
    "size": "yes — `size`; a side is at most 2048 px",
    "negative_prompt": "yes for Qwen-Image-2.1; Z-Image-Turbo runs without guidance and answers `400`",
    "guidance": "yes for Qwen-Image-2.1 as `guidance_scale`; Z-Image-Turbo answers `400`",
    "strength": "yes — `denoise_strength` on an edit (0 keeps your picture, 1 ignores it)",
    "references": "yes for Qwen-Image-2.1 — up to 10 pictures on an edit",
    "mask": "yes — `mask` on an edit; its transparent areas are painted anew",
    "control": "yes — `control_image` and `control_scale`; bring your own edge, depth or pose map",
    "control_weights": "yes — a `*controlnet*.safetensors` in the models directory",
    "lora": "yes — `<lora:name:scale>` in the text, or `load_lora_adapter`",
    "alpha": "yes for Qwen-Image-2.1 — `background: transparent`",
    "model": "yes — `model`",
    "vae_tiling": "yes, by itself above a megapixel, so a chat beside a big picture keeps answering",
    "preview": "yes for Z-Image and Qwen-Image-2.1 (plain/Turbo): `preview_interval` on the progress stream, or `stream` with `partial_images` on generations; other declared models send no halfway picture, only the finished one",
    "scheduler": "not yet — the model's own schedule",
    "snapback": "not yet",
    "references_redux": "not yet",
    "auto_mask": "not yet — you draw the mask yourself",
    "outpaint": "not yet",
    "upscale_softness": "yes — `softness` on SeedVR2 edits, 0 to 1 (default 0); this is pre-downsampling, not outpainting",
    "control_output": "not yet — Yunshu runs no preprocessor, so make the map yourself",
    "depth": "not yet — send your own depth map as `control_image`",
    "lora_bake": "not yet",
    "step_cache": "not yet — it loses detail, and a lossy shortcut is never on by default",
    "kv_cache": "not yet",
    "precision": "not yet — the checkpoint's own",
    "small_parts": "not yet — it loses detail",
    "prompt_enhance": "yes — `enhance_prompt: true` on Qwen-Image-2.1 (plain/Turbo), using its loaded encoder; opt-in, not with `control_image`; other models refuse it by name",
    "verify": "not yet",
    "captions": "not yet",
    "pixel_decode": "not yet",
    "concept": "not yet",
    "try_on": "not yet",
    "preset": "not yet",
    "quantize": "yes — `YUNSHU_IMAGE_QUANTIZE` (or `quantize` in the checkpoint's own `model_settings.json`), 4 or 8; off unless asked, and a level the checkpoint's files already carry wins over it — nothing is refused, nothing on disk is rewritten, and the stats say what runs",
    "metadata": "yes — `embed_metadata` on a picture request, or `YUNSHU_IMAGE_METADATA`; off unless asked, because a prompt inside a file somebody shares is told to everybody",
    "battery": "not yet",
}


def package_dir() -> Path | None:
    spec = importlib.util.find_spec("mflux")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


def _strings(call: ast.Call) -> list[str]:
    return [
        a.value
        for a in call.args
        if isinstance(a, ast.Constant) and isinstance(a.value, str)
    ]


def _option(call: ast.Call) -> str | None:
    """The parameter name of an ``add_argument`` call: its longest spelling."""
    names = _strings(call)
    if not names:
        return None
    name = max(names, key=len).lstrip("-").replace("-", "_")
    return _SHORT.get(name, name)


def _method_calls(node: ast.AST):
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            yield n.func.attr, n


def cli_interfaces(pkg: Path) -> list[tuple[str, str, str]]:
    """``(family, command, option)`` for every console command."""
    methods: dict[str, ast.FunctionDef] = {}
    for c in ast.parse((pkg / "cli/parser/parsers.py").read_text()).body:
        if isinstance(c, ast.ClassDef):
            methods |= {f.name: f for f in c.body if isinstance(f, ast.FunctionDef)}

    def options(node: ast.AST, seen: set[str]) -> list[str]:
        out: list[str] = []
        for attr, call in _method_calls(node):
            if attr == "add_argument":
                out += [o] if (o := _option(call)) else []
            elif attr in methods and attr not in seen:
                seen.add(attr)
                out += options(methods[attr], seen)
        return out

    info = next(pkg.parent.glob("mflux-*.dist-info"))
    rows = []
    for line in (info / "entry_points.txt").read_text().splitlines():
        if "=" not in line:
            continue
        command, target = (x.strip() for x in line.split("=", 1))
        module = target.split(":")[0]
        parts = module.split(".")
        family = parts[2] if parts[1] == "models" else "mflux"
        source = pkg.parent / (module.replace(".", "/") + ".py")
        for option in dict.fromkeys(options(ast.parse(source.read_text()), set())) or [
            "(no options)"
        ]:
            rows.append((family, command, option))
    return rows


def python_interfaces(pkg: Path) -> list[tuple[str, str, str]]:
    """``(family, Class.method, parameter)`` for the public calls of every model class."""
    wanted = (
        "__init__",
        "generate_image",
        "rewrite_prompt",
        "release_text_encoder",
        "save_model",
    )
    rows = []
    for path in sorted(pkg.glob("models/*/variants/**/*.py")):
        family = path.relative_to(pkg / "models").parts[0]
        for c in ast.parse(path.read_text()).body:
            if not isinstance(c, ast.ClassDef):
                continue
            methods = [f for f in c.body if isinstance(f, ast.FunctionDef)]
            if not any(f.name == "generate_image" for f in methods):
                continue
            for f in methods:
                if f.name not in wanted:
                    continue
                params = [
                    a.arg
                    for a in f.args.args + f.args.kwonlyargs
                    if a.arg not in ("self", "cls")
                ]
                rows += [
                    (family, f"{c.name}.{f.name}", p)
                    for p in params or ["(no parameters)"]
                ]
    return rows


def classify(family: str, interface: str, name: str) -> tuple[str, str, str, str]:
    """``(capability, status, where or reason, proof)``; capability "" for a name this file does not know."""
    capability = _FAMILY_CAPABILITY.get((family, name), CAPABILITY.get(name, ""))
    if name in ("(no options)", "(no parameters)"):
        capability = "tooling"
    method = interface.rpartition(".")[2]
    if (
        reason := REFUSED_COMMANDS.get(interface)
        or REFUSED_METHODS.get(method)
        or REFUSED_NAMES.get(name)
        or REFUSED.get(capability)
    ):
        return capability, "refused", reason, ""
    if offered := OFFERED.get(family, {}).get(capability):
        return capability, "offered", *offered
    if capability in PENDING.get(family, ()):
        return capability, "todo", "wired; its picture is not accepted yet", ""
    served = "" if family in OFFERED else " (family not served yet)"
    return capability, "todo", f"to do{served}", ""


def rows(pkg: Path) -> list[tuple[str, ...]]:
    return [
        (f, i, n, *classify(f, i, n))
        for f, i, n in cli_interfaces(pkg) + python_interfaces(pkg)
    ]


def render(pkg: Path) -> str:
    return "".join(
        "\t".join((*row[:-1], row[-1] or "-")) + "\n" for row in [HEADER, *rows(pkg)]
    )


DOC_BEGIN = (
    "{/* BEGIN mflux-surface (written by scripts/dev/mflux_surface.py --doc) */}"
)
DOC_END = "{/* END mflux-surface */}"
GUIDE = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "docs"
    / "guides"
    / "pictures.mdx"
)


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def doc_names(pkg: Path) -> dict[str, list[str]]:
    """capability -> the command-line spellings of mflux that mean it. Only real flags: a name that exists as a Python
    parameter alone is left out rather than dressed up as an option."""
    out: dict[str, list[str]] = {}
    for family, _command, name in cli_interfaces(pkg):
        if (
            cap := _FAMILY_CAPABILITY.get((family, name), CAPABILITY.get(name))
        ) and _flag(name) not in out.setdefault(cap, []):
            out[cap].append(_flag(name))
    return out


def with_us(cap: str) -> str:
    if cap in WITH_US:
        return WITH_US[cap]
    if reason := REFUSED.get(cap):
        return f"no — {reason}"
    return "not yet"


def render_doc(pkg: Path, locale: str = "en") -> str:
    """The guide's table without its markers: what a person can ask for, what mflux calls it, what happens when they
    ask. ``write_doc`` puts the markers around it; the test compares this with what the guide holds between them."""
    names = doc_names(pkg)
    translated = {}
    if locale != "en":
        import json

        translated = json.loads(
            Path(__file__).with_name("mflux_surface_i18n.json").read_text()
        )[locale]
        if translated.keys() != USER_WORDS.keys():
            raise ValueError(f"{locale}: translate every picture interface")
    lines = [
        "",
        "## Every picture interface mflux has",
        "",
        "What a person can ask of a picture model, and what happens when they ask. Read from the mflux that is installed",
        "([install](#install)). The table is written by `python scripts/dev/mflux_surface.py --doc`, and a test",
        "fails when an upgrade of mflux brings an option this table does not answer.",
        "",
        "| what you can ask for | mflux calls it | with us |",
        "|---|---|---|",
    ]
    if locale != "en":
        title, intro, columns = (
            (
                "圖片介面",
                "表格來自已安裝的 mflux；[安裝](#install)後以 `python scripts/dev/mflux_surface.py --doc` 更新。",
                "功能 | mflux 選項 | Yunshu 支援",
            )
            if locale == "zh-TW"
            else (
                "图片接口",
                "表格来自已安装的 mflux；[安装](#install)后用 `python scripts/dev/mflux_surface.py --doc` 更新。",
                "功能 | mflux 选项 | Yunshu 支持",
            )
        )
        lines = [
            "",
            "## " + title,
            "",
            intro,
            "",
            "| " + columns + " |",
            "|---|---|---|",
        ]
    for cap in _GROUPS:
        spelled = ", ".join(f"`{n}`" for n in names.get(cap, [])) or (
            "its Python call" if locale == "en" else "Python API"
        )
        label = translated[cap]["label"] if translated else USER_WORDS[cap]
        answer = translated[cap]["answer"] if translated else with_us(cap)
        lines.append(f"| {label} | {spelled} | {answer} |")
    lines += [""]
    return "\n".join(lines)


def write_doc(pkg: Path) -> None:
    """Put ``render_doc`` between the guide's markers, replacing whatever was there."""
    for locale in ("en", "zh-TW", "zh-CN"):
        page = (
            GUIDE
            if locale == "en"
            else GUIDE.with_name(GUIDE.stem + "." + locale + ".mdx")
        )
        block = f"{DOC_BEGIN}\n{render_doc(pkg, locale)}{DOC_END}"
        text = page.read_text()
        if DOC_BEGIN in text and DOC_END in text:
            head, _, rest = text.partition(DOC_BEGIN)
            text = head + block + "\n" + rest.partition(DOC_END)[2].strip("\n")
        else:
            text = text.rstrip("\n") + "\n\n" + block + "\n"
        page.write_text(text)


def main(argv: list[str] | None = None) -> int:
    pkg = package_dir()
    if pkg is None:
        print("mflux is not installed (the imagegen extra)", file=sys.stderr)
        return 1
    table = rows(pkg)
    argv = argv if argv is not None else sys.argv[1:]
    if "--write" in argv:
        TABLE.write_text(render(pkg))
    if "--doc" in argv:
        write_doc(pkg)
    unknown = sorted({r[2] for r in table if not r[3]})
    print(len(table), "rows", dict(collections.Counter(r[4] for r in table)))
    print("names without a capability:", unknown)
    return 1 if unknown else 0


if __name__ == "__main__":
    sys.exit(main())
