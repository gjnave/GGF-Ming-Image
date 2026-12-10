from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from urllib.parse import quote


APP_ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = APP_ROOT / "models"
CATALOG_PATH = APP_ROOT / "model_catalog.json"
ACTIVE_PATH = MODELS_ROOT / "active_models.json"
INSTALL_MARKER = MODELS_ROOT / "installed_quant.txt"
LEGACY_NAMES = {"diffusion": "ming-image.gguf", "text_encoder": "ling-mini.gguf"}
DEFAULT_ACTIVE = {"diffusion": "diffusion-q4", "text_encoder": "encoder-q4"}


def _catalog_data() -> dict:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def catalog(kind: str | None = None) -> list[dict]:
    entries = _catalog_data()["models"]
    return [item for item in entries if kind is None or item["kind"] == kind]


def entry_by_id(model_id: str, kind: str | None = None) -> dict:
    for item in catalog(kind):
        if item["id"] == model_id:
            return item
    raise ValueError(f"Unknown {kind or 'model'} selection: {model_id}")


def _kind_folder(kind: str) -> Path:
    if kind not in LEGACY_NAMES:
        raise ValueError(f"Unsupported model kind: {kind}")
    folder = MODELS_ROOT / kind
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _canonical_path(item: dict) -> Path:
    filename = item["filename"]
    if Path(filename).name != filename:
        raise ValueError("Catalog filenames must not contain directories")
    folder = _kind_folder(item["kind"])
    if item["version"] != "0.1":
        folder = folder / item["version"]
        folder.mkdir(exist_ok=True)
    return folder / filename


def _legacy_quant(kind: str) -> str | None:
    if not INSTALL_MARKER.is_file():
        return None
    value = INSTALL_MARKER.read_text(encoding="utf-8").strip().upper()
    if value.startswith("Q2_K"):
        return "Q2_K"
    if value.startswith("Q4_K_M"):
        return "Q4_K_M"
    return None


def _legacy_path(item: dict) -> Path | None:
    if item["version"] != "0.1" or item["quant"] != _legacy_quant(item["kind"]):
        return None
    return _kind_folder(item["kind"]) / LEGACY_NAMES[item["kind"]]


def installed_path(item: dict) -> Path | None:
    for candidate in (_canonical_path(item), _legacy_path(item)):
        if candidate is not None and candidate.is_file() and candidate.stat().st_size == item["bytes"]:
            return candidate
    return None


def active_ids() -> dict[str, str]:
    if not ACTIVE_PATH.is_file():
        return dict(DEFAULT_ACTIVE)
    try:
        raw = json.loads(ACTIVE_PATH.read_text(encoding="utf-8"))
        return {
            "diffusion": entry_by_id(raw["diffusion"], "diffusion")["id"],
            "text_encoder": entry_by_id(raw["text_encoder"], "text_encoder")["id"],
        }
    except (KeyError, ValueError, json.JSONDecodeError):
        return dict(DEFAULT_ACTIVE)


def active_model_paths() -> tuple[Path, Path]:
    selected = active_ids()
    paths = []
    for kind in ("diffusion", "text_encoder"):
        item = entry_by_id(selected[kind], kind)
        path = installed_path(item)
        if path is None:
            raise FileNotFoundError(f"Active {item['label']} is not downloaded. Open Model Manager.")
        paths.append(path)
    return paths[0], paths[1]


def _format_gb(size: int) -> str:
    return f"{size / 1_000_000_000:.2f} GB"


def model_choices(kind: str) -> list[tuple[str, str]]:
    active = active_ids()[kind]
    choices = []
    for item in catalog(kind):
        state = "installed" if installed_path(item) else "not downloaded"
        current = " · ACTIVE" if item["id"] == active else ""
        choices.append((f"{item['label']} · {_format_gb(item['bytes'])} · {state}{current}", item["id"]))
    return choices


def active_markdown() -> str:
    selected = active_ids()
    diffusion = entry_by_id(selected["diffusion"], "diffusion")
    encoder = entry_by_id(selected["text_encoder"], "text_encoder")
    return f"**Active models:** {diffusion['label']} · {encoder['label']}"


def inventory_markdown() -> str:
    selected = active_ids()
    rows = ["| Component | Model | Download | Status |", "|---|---|---:|---|"]
    for item in catalog():
        path = installed_path(item)
        partial = _canonical_path(item).with_suffix(_canonical_path(item).suffix + ".download")
        if path:
            state = "Active" if selected[item["kind"]] == item["id"] else "Installed"
        elif partial.is_file():
            state = f"Partial ({_format_gb(partial.stat().st_size)})"
        else:
            state = "Not downloaded"
        component = "Diffusion" if item["kind"] == "diffusion" else "Text encoder"
        rows.append(f"| {component} | {item['version']} · {item['quant']} | {_format_gb(item['bytes'])} | {state} |")
    return "\n".join(rows)


def _sha256(path: Path, progress=None) -> str:
    digest = hashlib.sha256()
    total = max(path.stat().st_size, 1)
    done = 0
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
            done += len(chunk)
            if progress is not None:
                progress((done, total), desc=f"Verifying {path.name}")
    return digest.hexdigest()


def _verify(item: dict, path: Path, progress=None) -> None:
    if path.stat().st_size != item["bytes"]:
        raise RuntimeError(f"Size check failed for {path.name}")
    actual = _sha256(path, progress)
    if actual.lower() != item["sha256"].lower():
        raise RuntimeError(f"SHA-256 check failed for {path.name}; the file was left in place")
    path.with_suffix(path.suffix + ".sha256-ok").write_text(actual + "\n", encoding="ascii")


def download_model(kind: str, model_id: str, progress=None) -> str:
    item = entry_by_id(model_id, kind)
    existing = installed_path(item)
    if existing is not None:
        if progress is not None:
            progress(0, desc=f"Checking existing {item['label']}")
        _verify(item, existing, progress)
        return f"{item['label']} is already installed and verified."

    target = _canonical_path(item)
    if target.exists():
        raise RuntimeError(f"{target.name} exists but has the wrong size. Delete it explicitly before downloading again.")
    partial = target.with_suffix(target.suffix + ".download")
    remaining = max(item["bytes"] - (partial.stat().st_size if partial.exists() else 0), 0)
    if shutil.disk_usage(target.parent).free < remaining + 1_000_000_000:
        raise RuntimeError(f"Not enough free space for {item['label']} plus verification headroom.")
    curl = shutil.which("curl.exe")
    if not curl:
        raise RuntimeError("Windows curl.exe was not found")
    data = _catalog_data()
    remote = quote(item["remote_path"], safe="/")
    repository = item.get("repository", data["repository"])
    revision = item.get("revision", data["revision"])
    url = f"https://huggingface.co/{repository}/resolve/{revision}/{remote}"
    if progress is not None:
        progress(0, desc=f"Downloading/resuming {item['label']} ({_format_gb(item['bytes'])})")
    print(f"Downloading {item['label']} ({_format_gb(item['bytes'])})...", flush=True)
    result = subprocess.run(
        [curl, "-fL", "--retry", "5", "--retry-delay", "5", "--continue-at", "-",
         "--progress-bar" if progress is None else "--no-progress-meter", "--output", str(partial), url],
        check=False,
        text=True,
        stderr=None if progress is None else subprocess.PIPE,
    )
    if result.returncode != 0:
        detail = (result.stderr or "").strip()
        raise RuntimeError(f"Download stopped with curl exit code {result.returncode}. The partial file was kept for resume. {detail}")
    _verify(item, partial, progress)
    partial.rename(target)
    partial_marker = partial.with_suffix(partial.suffix + ".sha256-ok")
    if partial_marker.exists():
        partial_marker.rename(target.with_suffix(target.suffix + ".sha256-ok"))
    return f"Downloaded and verified {item['label']}. Click Use selected to activate it."


def activate_pair(diffusion_id: str, encoder_id: str, progress=None) -> str:
    selected = {"diffusion": diffusion_id, "text_encoder": encoder_id}
    entries = [entry_by_id(model_id, kind) for kind, model_id in selected.items()]
    if entries[0]["version"] != entries[1]["version"]:
        raise ValueError("Choose diffusion and encoder files for the same Ming version.")
    for item in entries:
        path = installed_path(item)
        if path is None:
            raise RuntimeError(f"Download {item['label']} before activating this pair.")
        marker = path.with_suffix(path.suffix + ".sha256-ok")
        if not marker.is_file() or marker.read_text(encoding="ascii").strip() != item["sha256"]:
            _verify(item, path, progress)
    temporary = ACTIVE_PATH.with_suffix(".json.new")
    temporary.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, ACTIVE_PATH)
    return f"Activated Ming {entries[0]['version']}: {entries[0]['label']} and {entries[1]['label']}."


def activate_model(kind: str, model_id: str, progress=None) -> str:
    selected = active_ids()
    selected[kind] = model_id
    other = "text_encoder" if kind == "diffusion" else "diffusion"
    version = entry_by_id(model_id, kind)["version"]
    if entry_by_id(selected[other], other)["version"] != version:
        choices = [item for item in catalog(other) if item["version"] == version and installed_path(item)]
        if not choices:
            raise ValueError(f"Download a Ming {version} {other.replace('_', ' ')} first.")
        selected[other] = next((item["id"] for item in choices if item["quant"] == "Q4_K_M"), choices[0]["id"])
    return activate_pair(selected["diffusion"], selected["text_encoder"], progress)


def delete_model(kind: str, model_id: str, confirmation: str) -> str:
    item = entry_by_id(model_id, kind)
    if confirmation.strip() != "DELETE":
        raise RuntimeError("Type DELETE exactly before deleting model files")
    if active_ids()[kind] == item["id"]:
        raise RuntimeError(f"{item['label']} is active. Activate another {kind.replace('_', ' ')} first.")
    candidates = {_canonical_path(item), _canonical_path(item).with_suffix(_canonical_path(item).suffix + ".download")}
    legacy = _legacy_path(item)
    if legacy is not None:
        candidates.add(legacy)
    removed = []
    for path in candidates:
        if path.exists():
            if path.is_symlink() or not path.resolve().is_relative_to(MODELS_ROOT.resolve()):
                raise RuntimeError(f"Refusing to delete unsafe path: {path}")
            path.unlink()
            removed.append(path.name)
        marker = path.with_suffix(path.suffix + ".sha256-ok")
        if marker.exists():
            marker.unlink()
    if not removed:
        return f"No local files existed for {item['label']}."
    return f"Deleted {item['label']}: {', '.join(sorted(removed))}"
