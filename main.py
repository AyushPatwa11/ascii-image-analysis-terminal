#!/usr/bin/env python3
"""
CLI entrypoint for Intelligent Image Analysis and ASCII Art Generation System.

Usage example:
    python main.py --image sindhu.jpg --mode edge --density high --output sindhu_ascii.txt

This file wires together modules: image_loader, preprocessing, analysis, ascii_mapper, renderer, utils
"""
from __future__ import annotations

import argparse
from pathlib import Path

from image_loader import load_image
from image_preprocessing import (
    resize_for_terminal,
    to_grayscale,
    apply_canny_edges,
    apply_high_contrast,
)
from image_analysis import analyze_brightness_contrast, detect_faces
from ascii_mapper import map_pixels_to_ascii
from renderer import render_ascii_to_terminal, save_ascii_to_file
from utils import get_terminal_width, ensure_readable_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Intelligent Image Analysis and ASCII Art Generation System"
    )
    parser.add_argument("--image", "-i", required=True, help="Path to input image")
    parser.add_argument(
        "--mode",
        "-m",
        choices=("normal", "edge", "high-contrast"),
        default="normal",
        help="Rendering mode",
    )
    parser.add_argument(
        "--density",
        "-d",
        choices=("low", "medium", "high"),
        default="medium",
        help="ASCII density level",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Optional path to save ASCII output (txt). If omitted, saves to <image_name>_ascii.txt",
    )
    parser.add_argument(
        "--width",
        "-w",
        type=int,
        help="Optional terminal width override (characters)",
    )
    parser.add_argument(
        "--highlight",
        action="store_true",
        help="Highlight detected person and remove background (use digits for subject)",
    )
    parser.add_argument(
        "--enhance",
        action="store_true",
        help="Enhance (local contrast boost) on detected person while keeping background",
    )
    parser.add_argument(
        "--digitify",
        action="store_true",
        help="Bias mapping to digits for darker regions and reduce/background spaces",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.8,
        help="Gamma used when digitify is enabled (default: 1.8)",
    )
    parser.add_argument(
        "--bg-threshold",
        type=int,
        default=230,
        help="Pixel intensity threshold above which background becomes space in digitify mode",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    image_path = Path(args.image)
    if not ensure_readable_file(image_path):
        print(f"Error: cannot read image file: {image_path}")
        return 2

    try:
        img = load_image(str(image_path))
    except Exception as exc:  # defensive
        print(f"Failed to load image: {exc}")
        return 3

    term_width = args.width or get_terminal_width()
    # Resize while preserving aspect ratio and adapting to terminal character ratio
    resized = resize_for_terminal(img, target_width=term_width)

    gray = to_grayscale(resized)

    # Analysis
    stats = analyze_brightness_contrast(gray)
    faces = detect_faces(resized)

    # Preprocessing per mode
    if args.mode == "edge":
        processed = apply_canny_edges(gray)
    elif args.mode == "high-contrast":
        processed = apply_high_contrast(gray)
    else:
        processed = gray

    # Optional person highlighting / background removal
    person_mask = None
    if args.highlight or args.enhance or args.digitify:
        from image_analysis import create_person_mask

        person_mask = create_person_mask(resized, gray, edge_img=processed)

    # If enhance requested, boost contrast locally on subject area and blend
    if args.enhance and person_mask is not None:
        enhanced = apply_high_contrast(gray)
        # Blend: for pixels in mask use enhanced intensity, otherwise keep processed
        blended = processed.copy()
        blended[person_mask] = enhanced[person_mask]
        processed = blended

    # ASCII mapping
    ascii_lines = map_pixels_to_ascii(
        processed,
        density_level=args.density,
        mode=args.mode,
        mask=(person_mask if args.highlight else None),
        highlight=args.highlight,
        digitify=args.digitify,
        gamma=args.gamma,
        bg_threshold=args.bg_threshold,
    )

    # Render to terminal and optionally save
    render_ascii_to_terminal(ascii_lines)

    output_path = args.output or f"{image_path.stem}_ascii.txt"
    try:
        save_ascii_to_file(ascii_lines, output_path)
        print(f"Saved ASCII art to: {output_path}")
    except Exception as exc:  # defensive
        print(f"Failed to save ASCII art: {exc}")

    # Summary info for user
    print("Analysis summary:")
    print(f" - Mean brightness: {stats['mean']:.2f}")
    print(f" - Brightness stddev: {stats['std']:.2f}")
    print(f" - Faces detected: {len(faces)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
