"""
cli.py
Command-line interface for batch processing without the Streamlit UI.

Usage:
    python cli.py --input photo.jpg --ratio "2.39:1 Scope"
    python cli.py --input clip.mp4  --ratio "1.85:1 Flat" --nth 10 --output out/
"""

import argparse
import os
import cv2

from core.loader import load_input, frame_to_rgb
from core.detector import detect_important_regions
from core.crop_engine import generate_smart_crop, apply_crop
from core.scorer import compute_preservation_score
from core.reporter import generate_report, format_report
from core.video_processor import process_video
from core.aspect_ratio import ASPECT_RATIOS


def parse_args():
    p = argparse.ArgumentParser(description="Cinematic Framing Optimizer — CLI")
    p.add_argument("--input",  required=True, help="Path to image or video file")
    p.add_argument("--ratio",  default="2.39:1 Scope",
                   choices=list(ASPECT_RATIOS.keys()),
                   help="Target aspect ratio")
    p.add_argument("--nth",    type=int, default=5,
                   help="Video: process every Nth frame (default: 5)")
    p.add_argument("--output", default="output",
                   help="Output directory (default: ./output)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    print(f"\n📂  Loading: {args.input}")
    data = load_input(args.input)

    if data["type"] == "image":
        frame = data["frame"]
        w, h  = data["width"], data["height"]

        print("🤖  Running ML detection…")
        det   = detect_important_regions(frame)

        print("✂️   Computing smart crop…")
        ci    = generate_smart_crop(w, h, det["union_box"], args.ratio)
        score = compute_preservation_score(det["union_box"], ci)
        report = generate_report(w, h, args.ratio, det, ci, score)

        out_frame = apply_crop(frame, ci)
        out_path  = os.path.join(args.output, "reframed.jpg")
        cv2.imwrite(out_path, out_frame)
        print(f"✅  Saved: {out_path}")
        print("\n" + format_report(report))

    else:
        cap = data["cap"]
        w, h, fps = data["width"], data["height"], data["fps"] or 24.0

        print(f"🎞️   Processing video every {args.nth} frames…")
        def progress(p):
            bar = int(p * 40)
            print(f"\r  [{'█'*bar}{'░'*(40-bar)}] {int(p*100)}%", end="", flush=True)

        out_path = os.path.join(args.output, "reframed.mp4")
        tmp = process_video(cap, w, h, fps, args.ratio, args.nth, progress)
        cap.release()

        import shutil
        shutil.move(tmp, out_path)
        print(f"\n✅  Saved: {out_path}")


if __name__ == "__main__":
    main()