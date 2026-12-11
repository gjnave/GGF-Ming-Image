from __future__ import annotations

import argparse
import base64
from backend.profiles import PROFILES, ready, install_profile, install_shared
import json
from pathlib import Path
import random
import socket
import time

import gradio as gr

from backend.hardware import detect_hardware
from backend.inference import SUPPORTED_DIMENSIONS, generate_image
from backend.model_manager import (
    activate_model,
    active_ids,
    active_markdown,
    active_model_paths,
    delete_model,
    download_model,
    inventory_markdown,
    model_choices,
)


APP_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUTS = APP_ROOT / "outputs"


CSS = """
:root {
    --ggf-bg: #07101f;
    --ggf-panel: #111c2f;
    --ggf-line: #2a3b56;
    --ggf-ink: #e8eef9;
    --ggf-muted: #9db0cc;
    --ggf-gold: #f5b942;
}
body, .gradio-container {
    background: var(--ggf-bg) !important;
    color: var(--ggf-ink) !important;
}
.gradio-container {
    --body-background-fill: var(--ggf-bg);
    --body-text-color: var(--ggf-ink);
    --block-background-fill: var(--ggf-panel);
    --block-border-color: var(--ggf-line);
    --input-background-fill: #091425;
    --input-border-color: #3a4f70;
    --button-primary-background-fill: var(--ggf-gold);
    --button-primary-text-color: #111827;
}
.app-shell { max-width: 1320px; margin: auto; padding: 18px 12px 36px; }
.ggf-hero {
    background: linear-gradient(135deg, #0b1220, #172554);
    border: 1px solid #334a6b;
    border-radius: 18px;
    padding: 25px 28px;
    margin-bottom: 14px;
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(220px, .8fr) 150px;
    align-items: center;
    gap: 20px;
}
.ggf-hero .ggf-kicker {
    color: var(--ggf-gold);
    font-size: .78rem;
    font-weight: 800;
    letter-spacing: .14em;
}
.ggf-hero h1 { color: var(--ggf-gold); margin: 7px 0; font-size: clamp(1.8rem, 3vw, 2.6rem); }
.ggf-hero p { color: #dbeafe; margin: 0 0 8px; }
.ggf-profile {
    display: inline-block;
    margin: 3px 0 12px;
    padding: 5px 10px;
    border: 1px solid var(--ggf-gold);
    border-radius: 999px;
    background: #342b16;
    color: #ffe4a3;
    font-size: .84rem;
    font-weight: 800;
}
.ggf-hero a, .ggf-footer a { color: #8fc2ff; font-weight: 700; }
.ggf-hero .ggf-links { display: flex; gap: 10px 18px; flex-wrap: wrap; }
.ggf-hero-slogan {
    color: #f4f7fc;
    font-family: "Segoe UI Variable Display", "Segoe UI", Arial, sans-serif;
    font-size: clamp(1.3rem, 2.2vw, 1.9rem);
    font-weight: 750;
    letter-spacing: -.035em;
    line-height: 1.18;
    text-align: center;
}
.ggf-hero-slogan strong { color: var(--ggf-gold); font-weight: 800; }
.ggf-hero-logo { display: block; width: 150px; height: 150px; object-fit: cover; }
@media (max-width: 900px) { .ggf-hero { grid-template-columns: minmax(0, 1fr) 110px; } .ggf-hero-slogan { grid-column: 1 / -1; grid-row: 2; } .ggf-hero-logo { width: 110px; height: 110px; } }
@media (max-width:680px){.ggf-hero{padding:14px;grid-template-columns:minmax(0,1fr) 82px}.ggf-hero-logo{width:80px;height:80px}}
.ggf-gallery {cursor:zoom-in}
"""


def hardware_markdown():
    info = detect_hardware()
    status = "CUDA ready" if info.cuda_available else "CUDA unavailable"
    return (
        f"**{status}**  ·  **GPU:** {info.gpu_name}  ·  **VRAM:** {info.vram_total_gb} GB  "
        f"·  **Available RAM:** {info.system_ram_available_gb} / {info.system_ram_total_gb} GB"
    )


def run_generation(prompt, resolution, aspect_ratio, steps, seed, output_folder, progress=gr.Progress(track_tqdm=True)):
    if not ready():
        raise gr.Error("Open Settings and install a model profile before generating.")
    messages = []

    def update(message):
        messages.append(message)
        progress(0, desc=message)

    if not output_folder or not output_folder.strip():
        raise ValueError("Output folder cannot be empty")
    diffusion_path, encoder_path = active_model_paths()
    width, height = SUPPORTED_DIMENSIONS[int(resolution)][aspect_ratio]
    destination = Path(output_folder).expanduser() / (
        f"ming-{time.strftime('%Y%m%d-%H%M%S')}-{width}x{height}-seed{int(seed)}.png"
    )
    output, report = generate_image(
        prompt,
        width=width,
        height=height,
        steps=int(steps),
        seed=int(seed),
        output_path=destination,
        diffusion_path=diffusion_path,
        text_encoder_path=encoder_path,
        status_callback=update,
    )
    return [str(output)], json.dumps(report, indent=2), messages[-1]


def random_seed():
    return random.randint(0, 2_147_483_647)


def find_available_port(host: str, starting_port: int) -> int:
    if not 1 <= starting_port <= 65535:
        raise ValueError("Starting port must be between 1 and 65535")
    bind_host = host if host not in ("0.0.0.0", "::") else "0.0.0.0"
    for port in range(starting_port, 65536):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                probe.bind((bind_host, port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"No open TCP port was found from {starting_port} through 65535")


def _manager_outputs(message):
    selected = active_ids()
    return (
        message,
        inventory_markdown(),
        gr.update(choices=model_choices("diffusion"), value=selected["diffusion"]),
        gr.update(choices=model_choices("text_encoder"), value=selected["text_encoder"]),
        active_markdown(),
    )


def refresh_manager():
    return _manager_outputs("Model status refreshed.")


def _run_manager_action(action, kind, model_id, confirmation="", progress=None):
    try:
        if action in ("download", "activate"):
            install_shared(progress)
        if action == "download":
            message = download_model(kind, model_id, progress)
        elif action == "activate":
            message = activate_model(kind, model_id, progress)
        elif action == "delete":
            message = delete_model(kind, model_id, confirmation)
        else:
            raise ValueError(f"Unknown model action: {action}")
        return _manager_outputs(message)
    except Exception as exc:
        return _manager_outputs(f"**Action stopped:** {exc}")


def download_diffusion(model_id, progress=gr.Progress()):
    return _run_manager_action("download", "diffusion", model_id, progress=progress)


def activate_diffusion(model_id, progress=gr.Progress()):
    return _run_manager_action("activate", "diffusion", model_id, progress=progress)


def delete_diffusion(model_id, confirmation):
    return _run_manager_action("delete", "diffusion", model_id, confirmation)


def download_encoder(model_id, progress=gr.Progress()):
    return _run_manager_action("download", "text_encoder", model_id, progress=progress)


def activate_encoder(model_id, progress=gr.Progress()):
    return _run_manager_action("activate", "text_encoder", model_id, progress=progress)


def delete_encoder(model_id, confirmation):
    return _run_manager_action("delete", "text_encoder", model_id, confirmation)


def install_selected_profile(name, progress=gr.Progress()):
    try:
        return _manager_outputs(install_profile(name, progress))
    except Exception as exc:
        return _manager_outputs(f"Installation stopped: {exc}")

def build_app():
    theme = gr.themes.Base(
        primary_hue="amber",
        secondary_hue="blue",
        neutral_hue="slate",
        font=["Segoe UI", "Arial", "sans-serif"],
    )
    with gr.Blocks(title="Get Going Fast - Ming Image Standalone", theme=theme, css=CSS) as demo:
        logo = base64.b64encode((APP_ROOT / "assets/ggf-brain-logo.png").read_bytes()).decode("ascii")
        gr.HTML(
            '<header class="ggf-hero"><div><div class="ggf-kicker">GET GOING FAST · LOCAL AI</div>'
            '<h1>Ming Image</h1><p>Local image generation for Windows</p><nav class="ggf-links">'
            '<a href="https://getgoingfast.pro/tools/ming-image/" target="_blank" rel="noopener">GetGoingFast.pro ↗</a>'
            '<a href="https://www.youtube.com/@theaihobbyguy" target="_blank" rel="noopener">TheAIHobbyGuy ↗</a></nav></div>'
            '<div class="ggf-hero-slogan">Your Time Is Limited.<br><strong>Get Going Fast.</strong></div>'
            f'<img class="ggf-hero-logo" src="data:image/png;base64,{logo}" alt="Get Going Fast"></header>'
        )
        hardware = gr.Markdown(hardware_markdown())
        active_display = gr.Markdown(active_markdown() if ready() else "Install a model profile in Settings to start generating.")
        refresh = gr.Button("Refresh hardware", size="sm")
        refresh.click(hardware_markdown, outputs=hardware)
        with gr.Tabs(selected="generate" if ready() else "settings"):
            with gr.Tab("Settings", id="settings"):
                gr.Markdown("### Model installation")
                profile = gr.Dropdown(list(PROFILES), value=next(iter(PROFILES)), label="Model profile")
                install = gr.Button("Install / resume profile", variant="primary")
                manager_message = gr.Markdown("Choose a profile to install." if not ready() else "Models ready.")
                with gr.Accordion("Individual models", open=False):
                    gr.Markdown(
                        "Downloads are pinned, resumable, and SHA-256 verified. Diffusion and Ling Mini encoder "
                        "must belong to the same Ming version. Download both components before switching versions. Active models cannot be deleted."
                    )
                    with gr.Row():
                        with gr.Column():
                            diffusion_choice = gr.Dropdown(
                                choices=model_choices("diffusion"),
                                value=active_ids()["diffusion"],
                                label="Diffusion model",
                            )
                            with gr.Row():
                                diffusion_download = gr.Button("Download / resume")
                                diffusion_activate = gr.Button("Use selected", variant="primary")
                            diffusion_confirm = gr.Textbox(
                                label="Type DELETE to permanently remove the selected diffusion model",
                                placeholder="DELETE",
                            )
                            diffusion_delete = gr.Button("Delete selected diffusion", variant="stop")
                        with gr.Column():
                            encoder_choice = gr.Dropdown(
                                choices=model_choices("text_encoder"),
                                value=active_ids()["text_encoder"],
                                label="Ling Mini encoder GGUF",
                            )
                            with gr.Row():
                                encoder_download = gr.Button("Download / resume")
                                encoder_activate = gr.Button("Use selected", variant="primary")
                            encoder_confirm = gr.Textbox(
                                label="Type DELETE to permanently remove the selected text encoder",
                                placeholder="DELETE",
                            )
                            encoder_delete = gr.Button("Delete selected encoder", variant="stop")
                    manager_refresh = gr.Button("Refresh model status", size="sm")
                    model_inventory = gr.Markdown(inventory_markdown())

                    manager_outputs = [manager_message, model_inventory, diffusion_choice, encoder_choice, active_display]
                    manager_refresh.click(refresh_manager, outputs=manager_outputs)
                    diffusion_download.click(download_diffusion, inputs=diffusion_choice, outputs=manager_outputs)
                    diffusion_activate.click(activate_diffusion, inputs=diffusion_choice, outputs=manager_outputs)
                    diffusion_delete.click(
                        delete_diffusion,
                        inputs=[diffusion_choice, diffusion_confirm],
                        outputs=manager_outputs,
                    )
                    encoder_download.click(download_encoder, inputs=encoder_choice, outputs=manager_outputs)
                    encoder_activate.click(activate_encoder, inputs=encoder_choice, outputs=manager_outputs)
                    encoder_delete.click(
                        delete_encoder,
                        inputs=[encoder_choice, encoder_confirm],
                        outputs=manager_outputs,
                    )
                install.click(install_selected_profile, inputs=profile, outputs=manager_outputs)
            with gr.Tab("Generate", id="generate"):
                with gr.Row():
                    with gr.Column(scale=5):
                        prompt = gr.Textbox(
                            label="Describe the image",
                            placeholder="A weathered cowboy standing outside a saloon at sunset",
                            lines=7,
                        )
                        with gr.Row():
                            resolution = gr.Dropdown(
                                [1024, 2048],
                                value=1024,
                                label="Resolution class",
                                info="1024 is faster; 2048 uses substantially more memory.",
                            )
                            aspect_ratio = gr.Dropdown(
                                ["1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16"],
                                value="1:1",
                                label="Aspect ratio",
                                info="1:1 is the default. Wide and portrait presets keep a similar pixel budget.",
                            )
                            steps = gr.Slider(1, 30, value=14, step=1, label="Steps")
                            seed = gr.Number(value=42, precision=0, label="Seed")
                        output_folder = gr.Textbox(label="Output folder", value=str(DEFAULT_OUTPUTS))
                        randomize = gr.Button("Random seed", size="sm")
                        randomize.click(random_seed, outputs=seed)
                        generate = gr.Button("Generate image", variant="primary", size="lg")
                        status = gr.Textbox(label="Status", value="Ready", interactive=False)
                        gr.Markdown(
                            "<span class='ggf-note'>The first run loads large models. Keep the launcher window open. "
                            "Outputs and benchmark JSON files are saved in the outputs folder.</span>"
                        )
                    with gr.Column(scale=5):
                        image = gr.Gallery(
                            label="Generated image · click to expand",
                            type="filepath",
                            columns=1,
                            rows=1,
                            height=650,
                            object_fit="contain",
                            allow_preview=True,
                            preview=False,
                            show_fullscreen_button=True,
                            elem_classes="ggf-gallery",
                        )
                        metrics = gr.Code(label="Generation metrics", language="json")
                generate.click(
                    run_generation,
                    inputs=[prompt, resolution, aspect_ratio, steps, seed, output_folder],
                    outputs=[image, metrics, status],
                )
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    selected_port = find_available_port(args.host, args.port)
    if selected_port != args.port:
        print(f"Port {args.port} is busy. Using port {selected_port} instead.", flush=True)
    print(f"App: http://{args.host}:{selected_port}", flush=True)
    build_app().queue(default_concurrency_limit=1).launch(
        server_name=args.host,
        server_port=selected_port,
        inbrowser=args.open_browser,
        show_error=True,
    )


if __name__ == "__main__":
    main()
