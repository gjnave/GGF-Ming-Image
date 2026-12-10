from __future__ import annotations

import argparse
import json

from backend.inference import generate_image


def build_parser():
    parser = argparse.ArgumentParser(description="Generate an image with Ming-Image GGUF without ComfyUI")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    parser.add_argument("--diffusion", default=None, help="Path to the diffusion GGUF")
    parser.add_argument("--text-encoder", default=None, help="Path to the Ling Mini GGUF")
    return parser


def main():
    args = build_parser().parse_args()
    if not args.diffusion and not args.text_encoder:
        from backend.model_manager import active_model_paths
        args.diffusion, args.text_encoder = active_model_paths()
    _path, report = generate_image(
        args.prompt,
        width=args.width,
        height=args.height,
        steps=args.steps,
        seed=args.seed,
        output_path=args.output,
        diffusion_path=args.diffusion,
        text_encoder_path=args.text_encoder,
        status_callback=print,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
