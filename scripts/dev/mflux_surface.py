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
    "guidance": ("classifier-free guidance", "guidance cfg_end uncond_skip_layers"),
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
    "output": ("where the file goes", "output dir format save_full_image"),
    "metadata": (
        "settings saved in and read from the picture",
        "metadata no_metadata config_from_metadata",
    ),
    "preview": ("pictures of the steps", "stepwise_image_output_dir"),
    "tooling": (
        "mflux's own command line",
        "command fix print update check hf_symlink config resume dry_run paths i s r make_conf battery_percentage_stop_limit",
    ),
}
CAPABILITY = {
    name: cap for cap, (_, names) in _GROUPS.items() for name in names.split()
}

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

_IMAGE_TESTS = "tests/unit/test_images_multipart.py, READY-108-shots/1-text"
_QWEN_PARITY = "READY-108-shots/qwen-parity-int8off: the pixels of mflux's own call"
_QWEN_TEXT = "picture READY-108-shots/qwen-turbo-first/1-text"

#: family -> capability -> (where Yunshu offers it, proof). ``HTTP:`` names a request field, checked by the test. A
#: cell is here only with a test or a picture that was looked at and accepted; built but not yet seen is in ``PENDING``.
OFFERED: dict[str, dict[str, tuple[str, str]]] = {
    "z_image": {
        "prompt": ("HTTP:prompt", _IMAGE_TESTS),
        "seed": ("HTTP:seed", _IMAGE_TESTS),
        "size": ("HTTP:size", _IMAGE_TESTS),
        "steps": ("HTTP:num_inference_steps", _IMAGE_TESTS),
        "count": ("HTTP:n", "tests/unit/test_images_multipart.py"),
        "model": ("HTTP:model", _IMAGE_TESTS),
        "mask": ("HTTP:mask", "picture READY-108-shots/3-mask"),
        "control": (
            "HTTP:control_image, HTTP:control_scale",
            "picture READY-108-shots/4-controlnet",
        ),
        "control_weights": (
            "*controlnet*.safetensors in the models directory",
            "picture READY-108-shots/4-controlnet",
        ),
        "lora": (
            "<lora:name:scale> in the prompt, found in the models directory",
            "picture READY-108-shots/5-lora-on",
        ),
        "scheduler": (
            "setting YUNSHU_DIFFUSION_SCHEDULER (server-wide)",
            "tests/unit/test_images_multipart.py",
        ),
    },
    "qwen21": {
        "negative_prompt": ("HTTP:negative_prompt (not Turbo)", _QWEN_PARITY),
        "guidance": ("HTTP:guidance_scale (not Turbo)", _QWEN_PARITY),
        "mask": ("HTTP:mask", _QWEN_PARITY),
        "control": ("HTTP:control_image, HTTP:control_scale", _QWEN_PARITY),
        "control_weights": ("Qwen*ControlNet*.safetensors in the models directory", _QWEN_PARITY),
        "lora": ("<lora:name:scale> in the prompt, found in the models directory", _QWEN_PARITY),
        "prompt": ("HTTP:prompt", _QWEN_TEXT),
        "seed": ("HTTP:seed", _QWEN_TEXT),
        "size": ("HTTP:size", _QWEN_TEXT),
        "steps": ("HTTP:num_inference_steps", _QWEN_TEXT),
        "model": ("HTTP:model", _QWEN_TEXT),
        "count": ("HTTP:n", "tests/unit/test_images_route_qwen21.py"),
        "references": (
            "HTTP:image, HTTP:images",
            "tests/unit/test_images_route_qwen21.py",
        ),
        "alpha": ("HTTP:background", "tests/unit/test_qwen21_image_engine.py"),
    },
}
#: family -> capabilities that are wired but whose picture has not been accepted
PENDING: dict[str, tuple[str, ...]] = {
    "z_image": ("strength",),
    "qwen21": ("strength",),
        "negative_prompt",
        "guidance",
        "strength",
        "mask",
        "control",
        "control_weights",
        "lora",
    ),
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
    capability = CAPABILITY.get(name, "")
    if name in ("(no options)", "(no parameters)"):
        capability = "tooling"
    method = interface.rpartition(".")[2]
    if (
        reason := REFUSED_COMMANDS.get(interface)
        or REFUSED_METHODS.get(method)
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
    return "".join("\t".join(row) + "\n" for row in [HEADER, *rows(pkg)])


def main(argv: list[str] | None = None) -> int:
    pkg = package_dir()
    if pkg is None:
        print("mflux is not installed (the imagegen extra)", file=sys.stderr)
        return 1
    table = rows(pkg)
    if "--write" in (argv if argv is not None else sys.argv[1:]):
        TABLE.write_text(render(pkg))
    unknown = sorted({r[2] for r in table if not r[3]})
    print(len(table), "rows", dict(collections.Counter(r[4] for r in table)))
    print("names without a capability:", unknown)
    return 1 if unknown else 0


if __name__ == "__main__":
    sys.exit(main())
