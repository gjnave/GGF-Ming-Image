# Get Going Fast Ming Image Standalone

[![An illustrated moon gate framing mountains beneath a red crescent](assets/ming-image.jpg)](https://getgoingfast.pro/tools/ming-image/)

Windows-first local Ming-Image generation with a normal prompt box and no node graph.

## Install and run

Extract all files from the member ZIP, run installer.bat once, then open run.bat. For an existing installation, extract the new ZIP into the same folder and run update.bat. Open Settings, choose a Ming profile, and click Install / resume profile. Then open Generate.

For manual setup from this source, use Windows, Python 3.12, an NVIDIA CUDA driver, and Command Prompt in the repository folder:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
git clone https://github.com/inclusionAI/Ming-Image.git vendor\Ming-Image
git -C vendor\Ming-Image checkout 578e21e081a7cd385b6c79e36df7e419155681b1
.venv\Scripts\hf download inclusionAI/Ming-Image-0.1-Design --revision 208087ada1486931692c1896f38d4cd16ff3df82 --include "vae/config.json" "vae/diffusion_pytorch_model.safetensors" "scheduler/scheduler_config.json" "transformer/config.json" --local-dir models
.venv\Scripts\python verify_install.py --install-profile v02-q4
.venv\Scripts\python app.py --open-browser
```

Available profiles are `v02-q4`, `v02-fp8`, `q4` (0.1), and `q2` (0.1). Both 0.2 options share the 0.2 Q4 encoder. The app opens on localhost starting at port 7860.

Every generation loads the text encoder and diffusion model in sequence to control peak VRAM. Keep the Command Prompt window open. Outputs and matching benchmark JSON files are written to `outputs` unless another folder is supplied to the CLI.

The original Ming 0.1 Q4 development run on an RTX 4090 completed a 1024x1024, 12-step image with 14.22 GB peak allocated VRAM.

## Model Manager

Open **Model Manager** to download or switch models. For 0.2, download its Ling Mini Q4 encoder and either the Q4 or FP8 diffusion model. For 0.1, choose any of six diffusion quantizations and either its Q2 or Q4 encoder. Click **Use selected** on the diffusion model to switch versions. Downloads resume and use pinned revisions with SHA-256 verification.

Deletion requires typing `DELETE`, and the active model is protected. Activate a different model before deleting an old one. Existing installer-downloaded Q2/Q4 files are recognized in place rather than duplicated.

## Aspect ratios and preview

The app defaults to 1:1 and offers 4:3, 3:4, 3:2, 2:3, 16:9, and 9:16 presets in both 1024-class and 2048-class pixel budgets. Upstream documents square text-to-image buckets; the standalone app has additionally verified its 4:3 path locally. Click a generated image to open the larger gallery preview or use its fullscreen control.

## Command line

```bat
.venv\Scripts\python.exe generate.py --prompt "A weathered cowboy standing outside a saloon at sunset" --width 1024 --height 1024 --steps 14 --seed 42 --output outputs\cowboy.png
```

## Scope

This first build is text-to-image only. It does not install or run ComfyUI. See `ARCHITECTURE.md` for model internals, memory lifecycle, and deferred features.
