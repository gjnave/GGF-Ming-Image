from __future__ import annotations

import argparse
import json
from backend.model_manager import activate_pair, active_model_paths, download_model, entry_by_id, installed_path
from pathlib import Path

import torch

from backend.gguf_loader import load_gguf
from backend.hardware import detect_hardware


ROOT = Path(__file__).resolve().parent


def main():
    info = detect_hardware()
    if not info.cuda_available:
        raise RuntimeError("CUDA is not available in the installed PyTorch runtime")
    parser = argparse.ArgumentParser()
    parser.add_argument("--install-profile", choices=["v02-q4", "v02-fp8", "q4", "q2"])
    profile = parser.parse_args().install_profile
    if profile:
        prefix = "v02-" if profile.startswith("v02-") else ""
        quant = profile.split("-")[-1]
        ids = [prefix + "diffusion-" + quant, prefix + "encoder-" + ("q4" if quant == "fp8" else quant)]
        paths = []
        for kind, model_id in zip(("diffusion", "text_encoder"), ids):
            print(download_model(kind, model_id), flush=True)
            paths.append(installed_path(entry_by_id(model_id, kind)))
    else:
        paths = active_model_paths()
    if paths[0].suffix == ".safetensors":
        from safetensors import safe_open
        with safe_open(str(paths[0]), framework="pt") as checkpoint:
            keys = checkpoint.keys()
            if not any(key.endswith("._wscale") for key in keys):
                raise RuntimeError("Expected FP8 projection scales")
            diffusion_count = len(keys)
    else:
        diffusion_count = len(load_gguf(paths[0]).tensors)
        if diffusion_count != 519:
            raise RuntimeError(f"Unexpected diffusion tensor count: {diffusion_count}")
    encoder = load_gguf(paths[1])
    if "tokenizer_json" not in encoder.tensors or "query_tokens" not in encoder.tensors:
        raise RuntimeError("Ling Mini GGUF is missing tokenizer/query tensors")
    for relative in ("models/vae/config.json", "models/scheduler/scheduler_config.json", "models/transformer/config.json"):
        json.loads((ROOT / relative).read_text(encoding="utf-8"))
    print(f"CUDA: {torch.version.cuda} | GPU: {info.gpu_name} | VRAM: {info.vram_total_gb} GB")
    print(f"Diffusion tensors: {diffusion_count}")
    print(f"Ling Mini tensors: {len(encoder.tensors)}")
    if profile:
        print(activate_pair(*ids))
    print("Install verification: OK")


if __name__ == "__main__":
    main()
