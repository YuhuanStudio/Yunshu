"""Native MLX model management behind Ollama's request/response shapes.

Copies are persistent symlink names: weights are never duplicated. Pull accepts
Hugging Face MLX repositories; GGUF and Ollama registry blobs are unsupported.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from urllib.parse import quote

from fastapi import HTTPException

from yunshu_engine import paths

_LOCK = asyncio.Lock()
_PREFIX = ".ollama--"


def cancel_download(name: str) -> bool:
    """Cancel the active registry download for this repository; False when none runs."""
    from . import downloads

    hit = False
    for job in downloads.get_registry().jobs():
        if job.repo == name and job.state in downloads.ACTIVE:
            downloads.get_registry().cancel(job.id)
            hit = True
    return hit


def model_link(name: str) -> Path:
    if (
        not isinstance(name, str)
        or not name.strip()
        or name.startswith("/")
        or any(p in ("", ".", "..") for p in name.split("/"))
        or "\\" in name
        or "\x00" in name
    ):
        raise HTTPException(400, "invalid model name")
    return paths.models_dir() / (_PREFIX + quote(name, safe=""))


def manager_for(request, permission):
    registry = request.app.state.registry
    from .auth_guard import check_permission as _check_permission

    _check_permission(request, permission)
    manager = registry.model_manager
    if manager is None:
        raise HTTPException(
            400, "Model management requires --models-dir (multi-model mode)"
        )
    return manager


def registered_entry(manager, name):
    # Inference wildcard aliases are not model names and must not authorize
    # deleting an unrelated checkpoint or make an unpulled repository look present.
    for wanted in (name, name.removesuffix(":latest")):
        for entry in manager.list_entries():
            if entry.model_id.lower() == wanted.lower():
                return entry
    return None


def entry_for(manager, name):
    entry = registered_entry(manager, name)
    if entry is None:
        raise HTTPException(404, f"model '{name}' not found")
    return entry


async def copy_model(request, source: str, destination: str):
    manager = manager_for(request, "can_load_models")
    target = model_link(destination)
    async with _LOCK:
        entry = entry_for(manager, source)
        if (
            registered_entry(manager, destination) is not None
            or target.exists()
            or target.is_symlink()
        ):
            raise HTTPException(409, f"model '{destination}' already exists")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(Path(entry.model_path).resolve(), target_is_directory=True)
        try:
            manager.register_model(
                destination,
                str(target),
                estimated_bytes=entry.estimated_bytes,
                model_type=entry.model_type,
            )
        except Exception:
            target.unlink()
            raise


async def delete_model(request, name: str):
    manager = manager_for(request, "can_unload_models")
    async with _LOCK:
        entry = entry_for(manager, name)
        target = Path(entry.model_path)
        root = paths.models_dir().resolve()
        # Delete only names/data in the configured model directory. A symlink is
        # unlinked, never followed into an external checkpoint or HF cache.
        if not target.parent.resolve().is_relative_to(root) or target == root:
            raise HTTPException(
                400, "This model is outside the configured models directory"
            )
        if not target.is_symlink():
            if not target.resolve().is_relative_to(root):
                raise HTTPException(
                    400, "Model path escapes the configured models directory"
                )
            if any(
                e.model_id != entry.model_id
                and Path(e.model_path).resolve() == target.resolve()
                for e in manager.list_entries()
            ):
                raise HTTPException(
                    409, "Delete model copies referring to this checkpoint first"
                )
        if entry.is_loaded and not await manager.unload_model(entry.model_id):
            raise HTTPException(409, f"model '{name}' is in use")
        try:
            manager.unregister_model(entry.model_id)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc
        if target.is_symlink():
            target.unlink()
        else:
            await asyncio.to_thread(shutil.rmtree, target)


def _pull_target(manager, name: str) -> Path | None:
    """Validate a pull request; None when the model is already registered."""
    target = model_link(name)
    if registered_entry(manager, name):
        return None
    if len(name.split("/")) != 2 or ":" in name:
        raise HTTPException(
            400,
            "Use a Hugging Face MLX repository id (org/name); Ollama registry / GGUF models are unsupported",
        )
    return target


def check_pull(request, name: str) -> None:
    """Auth, mode and name errors of a pull, raised before a streamed answer starts."""
    _pull_target(manager_for(request, "can_load_models"), name)


def _link_pulled(manager, name: str, target: Path):
    """After the download: check it is a native safetensors model, link and register it."""

    def finish(job) -> None:
        snapshot = Path(job.path or "")
        if not (snapshot / "config.json").is_file() or not any(
            snapshot.glob("*.safetensors")
        ):
            raise RuntimeError(
                "Repository is not a native safetensors model; GGUF conversion is unsupported"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            raise RuntimeError(f"model '{name}' already exists on disk")
        target.symlink_to(snapshot.resolve(), target_is_directory=True)
        try:
            manager.register_model(name, str(target))
        except Exception:
            target.unlink()
            raise
        job.registered = True

    return finish


async def start_pull(request, name: str):
    """Queue the download on the shared registry; None when the model is already here."""
    from . import downloads

    manager = manager_for(request, "can_load_models")
    async with _LOCK:
        target = _pull_target(manager, name)
        if target is None:
            return None
        reg = downloads.get_registry()
        try:
            await asyncio.to_thread(reg.preflight, name, None, None, None)
        except downloads.InsufficientDiskError as exc:
            raise HTTPException(507, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(400, f"model '{name}' download failed") from exc
        return reg.submit(name, on_complete=_link_pulled(manager, name, target))


async def pull_model(request, name: str):
    """Blocking pull (``stream: false``): returns when the model is registered."""
    job = await start_pull(request, name)
    if job is None:
        return
    await asyncio.to_thread(job.wait)
    if job.state != "done":
        raise HTTPException(400, f"model '{name}' download failed")


async def pull_events(request, name: str):
    """Ollama's streamed pull: status lines, then ``pulling`` progress, then ``success``.

    The registry job is one aggregate layer (total/completed are real bytes across all
    files). A client disconnect does not cancel the download; DELETE the job to do that.
    """
    import hashlib
    import json

    yield {"status": "pulling manifest"}
    try:
        job = await start_pull(request, name)
    except HTTPException as exc:
        yield {"error": str(exc.detail)}
        return
    if job is None:
        yield {"status": "success"}
        return
    digest = "sha256:" + hashlib.sha256(name.encode()).hexdigest()
    last = None
    while True:
        done = job.finished_event.is_set()
        view = job.to_dict()
        if view["state"] == "failed":
            yield {"error": view["error"] or f"model '{name}' download failed"}
            return
        if view["state"] == "cancelled":
            yield {"error": "download cancelled"}
            return
        line = {
            "status": f"pulling {digest[7:19]}",
            "digest": digest,
            "total": view["bytes_total"],
            "completed": view["bytes_done"],
        }
        key = json.dumps(line)
        if key != last:
            yield line
            last = key
        if done:
            break
        await asyncio.sleep(0.5)
    yield {"status": "success"}
