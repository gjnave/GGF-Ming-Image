"""Install complete model profiles from Settings, including the shared decoder."""
import hashlib
from pathlib import Path
import subprocess

from .model_manager import MODELS_ROOT, active_model_paths, activate_pair, download_model

PROFILES = {
    "0.2 Design Q4 (17.5 GB)": ("v02-diffusion-q4", "v02-encoder-q4"),
    "0.2 Design FP8 (19.24 GB)": ("v02-diffusion-fp8", "v02-encoder-q4"),
    "0.1 Design Q4": ("diffusion-q4", "encoder-q4"),
    "0.1 Design Q2": ("diffusion-q2", "encoder-q2"),
}
BASE_URL = "https://huggingface.co/inclusionAI/Ming-Image-0.1-Design/resolve/208087ada1486931692c1896f38d4cd16ff3df82/"
SHARED = {
    "vae/diffusion_pytorch_model.safetensors": "06520463778e64dca1039c7447890065ee220bc408d15412182e5c3e06f304f1",
    "vae/config.json": "8db67ee46bb5810ed819d698a8acfc95936d157fe68b66c9ed16b2d5ea04413e",
    "scheduler/scheduler_config.json": "79bd98cddf1a60d365f3072d713ffad832239f57c837bba0e9da3cff40bfafc5",
    "transformer/config.json": "9a64223dd9858f5a1120f4593534173b57741bb8ec4bac53f1636058c820abcd",
}

def ready():
    try:
        active_model_paths()
    except FileNotFoundError:
        return False
    return all((MODELS_ROOT / path).is_file() for path in SHARED)

def verified(path: Path, expected: str):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected

def install_shared(progress):
    for name, expected in SHARED.items():
        target = MODELS_ROOT / name
        progress(0, desc=f"Checking {name}")
        if verified(target, expected):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".download")
        subprocess.run(["curl.exe", "-fLsS", "--retry", "3", "-C", "-", "-o", str(partial), BASE_URL + name], check=True)
        if not verified(partial, expected):
            # Keep the invalid partial for inspection and leave a fresh resume path.
            from uuid import uuid4
            partial.rename(partial.with_name(partial.name + ".invalid-" + uuid4().hex))
            raise ValueError(f"Verification failed for {name}. Click Install to retry.")
        partial.replace(target)

def install_profile(name, progress):
    diffusion, encoder = PROFILES[name]
    install_shared(progress)
    download_model("diffusion", diffusion, progress)
    download_model("text_encoder", encoder, progress)
    return activate_pair(diffusion, encoder, progress)
