# Ming Image Standalone architecture

## Research result

The official Ming-Image implementation is a BF16 Diffusers pipeline wrapped by a Ling/Bailing multimodal language model. Its public text-to-image checkpoint contains a 6B diffusion transformer, the Ling Mini 2.0 conditioning model, a 16-channel Qwen-image VAE, and a FlowMatch Euler scheduler. Official defaults are 12 steps, CFG 1.0, and 2048 square output; 1024 square is the practical first test. The official validated BF16 deployment requires at least 80 GiB of GPU memory.

The RebelAI GGUF release preserves the original Diffusers tensor names. Its diffusion quants deliberately retain 309 critical tensors in BF16 and use higher precision for attention and FFN down-projection weights. Ling Mini is a routed MoE encoder and is available in Q2 and Q4 variants. The GGUF files use memory-mapped packed tensors and must be dequantized only when each operation runs.

Current ComfyUI support identifies Ming as a specialized 3840-wide, 30-layer transformer with a 16-channel VAE. ComfyUI-GGUF normally merges Diffusers Q/K/V weights into a fused tensor. That ordinary assignment is invalid for packed GGUF rows because physical byte widths differ from logical tensor widths. The standalone path does not merge Q/K/V: it keeps the official separate projections, which removes that conversion problem entirely.

## Components

- `backend/gguf_loader.py`: memory-maps GGUF weights and preserves logical shapes.
- `backend/quant_ops.py`: dequantizes individual linear, embedding, and MoE expert tensors at operation time.
- `backend/text_encoder.py`: standalone text-only Ling Mini conditioning path. It implements the Bailing MoE thinker, 28-layer connector, learned query tokens, and the direct-VLM projection. Image-reference encoding is intentionally not part of this first milestone.
- `backend/inference.py`: lifecycle manager. It encodes the prompt, releases the text encoder, loads/runs the diffusion transformer, decodes with the VAE, saves the PNG, and records timing/VRAM/RAM.
- `generate.py`: required command-line surface.
- `app.py`: GGF-branded local GUI. It calls the same backend; UI and inference remain separate.

## Memory lifecycle

1. Memory-map the Ling Mini GGUF on system RAM.
2. Run prompt encoding with packed weights moved/dequantized per layer.
3. Return conditioning tensors to CPU and destroy the text encoder.
4. Empty the CUDA cache.
5. Memory-map and run the diffusion GGUF with on-demand dequantization.
6. Decode the final latent with the small BF16 VAE.
7. Save the PNG and release the diffusion/VAE objects.

GGUF file size is not treated as VRAM consumption. Peak use includes packed weights, transient dequantized weights, attention activations, CUDA workspaces, and the VAE.

## Model policy

The installer downloads the selected version and precision. Ming 0.2 offers Abiray Q4_K_M diffusion or jmcgomes scaled FP8 diffusion with the same Abiray 0.2 Q4_K_M encoder. The FP8 loader multiplies each stored projection by its scale in BF16 before inference. Both releases use identical VAE weights and transformer, VAE and scheduler configuration.

Original 0.1 profiles:

- Q4 diffusion + Q4 Ling Mini: quality-oriented default. This path completed a real 1024x1024, 12-step generation on the RTX 4090 development system with 14.22 GB peak allocated VRAM and 16.91 GB peak reserved VRAM.
- Q2 diffusion + Q2 Ling Mini: lower-storage alternative. Its files and tensor headers are supported by the same backend, but this build has not yet completed a measured Q2 image-generation run.

The Q4 measurement is specific to the tested system and is not a universal minimum. Model paths remain explicit CLI arguments and can be replaced without code changes.

The local GUI also provides a pinned model catalog. It can download/resume all six RebelAI diffusion levels (Q2/Q3/Q4/Q5/Q6/Q8) and both available Ling Mini levels (Q2/Q4), verify size and SHA-256, then store the independently selected active IDs in `models/active_models.json`. Existing installer-downloaded generic filenames are mapped to their selected quantization instead of copied. A model can be permanently deleted only after the user types `DELETE`, and active models are protected from deletion.

## Dependency boundary

ComfyUI is not installed, imported, launched, or used as a server. The backend reuses the independently packaged `gguf` parser and an Apache-2.0-style packed dequantization strategy derived from ComfyUI-GGUF. Ming architecture details were cross-checked against current ComfyUI support. Required notices are retained in `THIRD_PARTY_NOTICES.md`.

## Current milestone boundary

Text-to-image at 1024x1024 is the completed first target. The verified Q4 run produced a valid 1024x1024 RGBA PNG at 12 steps. The official text-to-image interface documents square 1024 and 2048 buckets; this standalone additionally exposes equal-pixel-budget wide/portrait presets, with 1152x864 verified locally. Layer decomposition, reference-image editing, and automatic GPU recommendations remain intentionally deferred.
