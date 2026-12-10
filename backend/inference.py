from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
import sys
import time

import torch
from torch import nn

from .gguf_loader import load_gguf
from .hardware import ResourceMeter, detect_hardware
from .quant_ops import (
    assert_no_meta_parameters,
    assign_gguf_weights,
    replace_linear_modules,
    stage_packed_weights,
)
from .text_encoder import LingMiniEncoder


APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = APP_ROOT / "models"
DEFAULT_OUTPUTS = APP_ROOT / "outputs"
OFFICIAL_SOURCE = APP_ROOT / "vendor" / "Ming-Image"
SUPPORTED_DIMENSIONS = {
    1024: {
        "1:1": (1024, 1024),
        "4:3": (1152, 864),
        "3:4": (864, 1152),
        "3:2": (1216, 832),
        "2:3": (832, 1216),
        "16:9": (1344, 768),
        "9:16": (768, 1344),
    },
    2048: {
        "1:1": (2048, 2048),
        "4:3": (2304, 1728),
        "3:4": (1728, 2304),
        "3:2": (2432, 1664),
        "2:3": (1664, 2432),
        "16:9": (2688, 1536),
        "9:16": (1536, 2688),
    },
}


def _load_official_modules():
    if not (OFFICIAL_SOURCE / "diffusion" / "transformer.py").is_file():
        raise FileNotFoundError(
            "Pinned official Ming-Image source is missing. Run installer.bat first."
        )
    source = str(OFFICIAL_SOURCE)
    if source not in sys.path:
        sys.path.insert(0, source)
    from diffusion.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
    from diffusion.pipeline import ImageGenerationPipeline
    from diffusion.transformer import DiffusionTransformer
    return AutoencoderKLQwenImage, ImageGenerationPipeline, DiffusionTransformer


class TransformerAdapter(nn.Module):
    def __init__(self, transformer):
        super().__init__()
        self.transformer = transformer
        self.config = transformer.config
        self.in_channels = transformer.in_channels

    @property
    def dtype(self):
        return torch.bfloat16

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        return_dict=False,
        ref_hidden_states=None,
        encoder_hidden_states_2=None,
        **kwargs,
    ):
        device = hidden_states[0].device
        captions = None
        direct = None
        if encoder_hidden_states is not None:
            captions = [value.to(device=device, dtype=torch.bfloat16) for value in encoder_hidden_states]
        if encoder_hidden_states_2 is not None:
            direct = [value.to(device=device, dtype=torch.bfloat16) for value in encoder_hidden_states_2]
        output = self.transformer(
            x=hidden_states,
            cap_feats=captions,
            t=timestep,
            ref_x=ref_hidden_states,
            cap_feats_2=direct,
            return_dict=False,
        )
        if isinstance(output, tuple):
            return output
        return (output,)


def _empty_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_text_encoder(path: Path, device: torch.device):
    logging.info("Indexing Ling Mini GGUF: %s", path)
    state = load_gguf(path)
    model = LingMiniEncoder.from_gguf(state).eval()
    model.to(device=device, dtype=torch.bfloat16)
    stage_packed_weights(model, device)
    return model, state


def _load_diffusion(path: Path, config_path: Path, device: torch.device):
    from accelerate import init_empty_weights

    _autoencoder, _pipeline, transformer_class = _load_official_modules()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.pop("_class_name", None)
    config.pop("_diffusers_version", None)
    config.pop("_name_or_path", None)
    config.pop("siglip_feat_dim", None)
    with init_empty_weights():
        model = transformer_class(**config)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        weights = load_file(str(path))
        scales = [key for key in weights if key.endswith("._wscale")]
        if not scales:
            raise ValueError("Expected a scaled Ming 0.2 FP8 diffusion checkpoint")
        for key in scales:
            name = key.removesuffix("._wscale")
            layer = model.get_submodule(name)
            packed = weights[name + ".weight"]
            if not isinstance(layer, nn.Linear) or packed.dtype != torch.float8_e4m3fn:
                raise ValueError(f"Invalid FP8 projection: {name}")
            if tuple(layer.weight.shape) != tuple(packed.shape) or weights[key].numel() != 1:
                raise ValueError(f"Invalid scaled FP8 dimensions: {name}")
            # Reconstruct in BF16 on the GPU one projection at a time. This path
            # uses ordinary CUDA BF16 matmuls, including on Ampere and Ada.
            weights[name + ".weight"] = packed.to(device, torch.bfloat16).mul_(weights.pop(key).item())
        model.load_state_dict(weights, strict=True, assign=True)
        return model.eval().to(device=device, dtype=torch.bfloat16), None
    replace_linear_modules(model)
    state = load_gguf(path)
    loaded, ignored = assign_gguf_weights(model, state.tensors)
    if ignored:
        logging.warning("Ignored %d unrecognized diffusion tensors: %s", len(ignored), ignored[:8])
    if len(loaded) < 500:
        raise RuntimeError(f"Only {len(loaded)} diffusion tensors were accepted; expected at least 500")
    assert_no_meta_parameters(model)
    model.eval().to(device=device, dtype=torch.bfloat16)
    stage_packed_weights(model, device)
    return model, state


def _build_pipeline(transformer, models_root: Path, device: torch.device):
    from diffusers import FlowMatchEulerDiscreteScheduler

    autoencoder_class, pipeline_class, _transformer_class = _load_official_modules()
    vae = autoencoder_class.from_pretrained(
        str(models_root),
        subfolder="vae",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).eval()
    vae.input_channels = 4
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        str(models_root), subfolder="scheduler", local_files_only=True
    )
    scheduler.config["use_dynamic_shifting"] = True
    adapter = TransformerAdapter(transformer)
    pipeline = pipeline_class(
        vae=vae,
        transformer=adapter,
        text_encoder=None,
        tokenizer=None,
        scheduler=scheduler,
    )
    pipeline.set_progress_bar_config(desc="Ming Image")
    pipeline.to(device)
    return pipeline


def validate_request(width: int, height: int, steps: int, seed: int):
    supported = {size for bucket in SUPPORTED_DIMENSIONS.values() for size in bucket.values()}
    if (width, height) not in supported:
        raise ValueError("Use one of the supported 1024-class or 2048-class aspect-ratio presets")
    if not 1 <= steps <= 50:
        raise ValueError("Steps must be between 1 and 50")
    if seed < 0:
        raise ValueError("Seed must be zero or greater")


def _unused_output_path(requested: Path) -> Path:
    if not requested.exists() and not requested.with_suffix(".json").exists():
        return requested
    for index in range(1, 10_000):
        candidate = requested.with_name(f"{requested.stem}-{index}{requested.suffix}")
        if not candidate.exists() and not candidate.with_suffix(".json").exists():
            return candidate
    raise RuntimeError(f"Could not allocate an unused output filename near: {requested}")


@torch.inference_mode()
def generate_image(
    prompt: str,
    *,
    width: int = 1024,
    height: int = 1024,
    steps: int = 14,
    seed: int = 42,
    output_path: str | Path | None = None,
    diffusion_path: str | Path | None = None,
    text_encoder_path: str | Path | None = None,
    models_root: str | Path = DEFAULT_MODELS,
    status_callback=None,
):
    validate_request(width, height, steps, seed)
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty")
    hardware = detect_hardware()
    if not hardware.cuda_available:
        raise RuntimeError("A working NVIDIA CUDA GPU was not detected")

    models_root = Path(models_root).expanduser().resolve()
    diffusion_path = Path(diffusion_path or models_root / "diffusion" / "ming-image.gguf").resolve()
    text_encoder_path = Path(text_encoder_path or models_root / "text_encoder" / "ling-mini.gguf").resolve()
    transformer_config = models_root / "transformer" / "config.json"
    for required in (
        diffusion_path,
        text_encoder_path,
        transformer_config,
        models_root / "vae" / "config.json",
        models_root / "vae" / "diffusion_pytorch_model.safetensors",
        models_root / "scheduler" / "scheduler_config.json",
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Required model file is missing: {required}")

    if output_path is None:
        DEFAULT_OUTPUTS.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        output_path = DEFAULT_OUTPUTS / f"ming-{stamp}-seed{seed}.png"
    else:
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path = _unused_output_path(output_path)

    device = torch.device("cuda:0")
    if status_callback:
        status_callback("Loading Ling Mini text encoder...")
    with ResourceMeter() as meter:
        encoder, encoder_state = _load_text_encoder(text_encoder_path, device)
        if status_callback:
            status_callback("Encoding prompt...")
        cap_feats, direct_context = encoder.encode(prompt, device)
        del encoder
        del encoder_state
        _empty_cuda()

        if status_callback:
            status_callback("Loading Ming diffusion model...")
        transformer, diffusion_state = _load_diffusion(diffusion_path, transformer_config, device)
        pipeline = _build_pipeline(transformer, models_root, device)
        if status_callback:
            status_callback(f"Generating {width}x{height} image ({steps} steps)...")
        negative_cap = torch.zeros_like(cap_feats)
        negative_direct = torch.zeros_like(direct_context)
        result = pipeline(
            prompt_embeds=list(cap_feats.unbind(0)),
            negative_prompt_embeds=list(negative_cap.unbind(0)),
            prompt_embeds_2=list(direct_context.unbind(0)),
            negative_prompt_embeds_2=list(negative_direct.unbind(0)),
            guidance_scale=1.0,
            generator=torch.Generator(device="cpu").manual_seed(seed),
            num_inference_steps=steps,
            height=height,
            width=width,
            device=device,
            sample_mode="argmax",
        )
        image = result.images[0]
        image.save(output_path)
        del pipeline
        del transformer
        del diffusion_state
        _empty_cuda()

    report = {
        "output": str(output_path),
        "prompt": prompt,
        "diffusion_file": diffusion_path.name,
        "text_encoder_file": text_encoder_path.name,
        "width": width,
        "height": height,
        "steps": steps,
        "seed": seed,
        "gpu": hardware.gpu_name,
        "vram_total_gb": hardware.vram_total_gb,
        "system_ram_total_gb": hardware.system_ram_total_gb,
        **meter.report(),
    }
    report_path = output_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if status_callback:
        status_callback(f"Saved: {output_path}")
    return output_path, report
