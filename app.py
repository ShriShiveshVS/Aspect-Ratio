"""
app.py
Streamlit UI for ML-Based Cinematic Aspect Ratio & Framing Optimizer.
Run with: streamlit run app.py
"""

import os
import tempfile
import cv2
import numpy as np
import streamlit as st
from PIL import Image

from core.loader import load_input, frame_to_rgb
from core.detector import detect_important_regions, draw_detections
from core.aspect_ratio import ASPECT_RATIOS, aspect_label
from core.crop_engine import generate_smart_crop, apply_crop, draw_crop_box
from core.scorer import compute_preservation_score
from core.reporter import generate_report, format_report
from core.video_processor import process_video

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cinematic Framing Optimizer",
    page_icon="🎬",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #0d0d0d;
        color: #e8e8e8;
    }
    h1, h2, h3 {
        font-family: 'Bebas Neue', sans-serif;
        letter-spacing: 2px;
        color: #f5c518;
    }
    .stButton>button {
        background: linear-gradient(135deg, #f5c518, #e0a800);
        color: #0d0d0d;
        font-weight: 700;
        border: none;
        border-radius: 6px;
        padding: 0.6rem 2rem;
        font-size: 1rem;
        letter-spacing: 1px;
        transition: all 0.2s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(245,197,24,0.4);
    }
    .report-box {
        background: #1a1a1a;
        border-left: 4px solid #f5c518;
        padding: 1.2rem 1.6rem;
        border-radius: 6px;
        font-family: 'Courier New', monospace;
        font-size: 0.85rem;
        white-space: pre;
        line-height: 1.7;
        color: #cccccc;
    }
    .score-chip {
        display: inline-block;
        padding: 0.3rem 1rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.1rem;
    }
    div[data-testid="stImage"] img {
        border-radius: 6px;
        border: 1px solid #2a2a2a;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center;font-size:3rem;'>🎬 Cinematic Framing Optimizer</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center;color:#888;font-size:0.95rem;'>ML-powered aspect ratio conversion for theatrical & OTT delivery</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Sidebar controls ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    ratio_name = st.selectbox(
        "Target Aspect Ratio",
        list(ASPECT_RATIOS.keys()),
        help="Choose the cinematic format you want to convert to.",
    )
    nth_frame = st.slider(
        "Video: process every Nth frame",
        min_value=1, max_value=30, value=10,
        help="Lower = more accurate but slower.",
    )
    st.markdown("---")
    st.markdown(
        "**Supported formats**\n- Images: JPG, PNG, BMP\n- Video: MP4, MOV, AVI, MKV"
    )
    st.markdown("---")
    st.markdown("*Film-tech mini project — powered by YOLOv8n + OpenCV*")

# ── File upload ────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload Image or Video",
    type=["jpg", "jpeg", "png", "bmp", "mp4", "mov", "avi", "mkv"],
)

if uploaded is None:
    st.info("👆 Upload an image or video file to get started.")
    st.stop()

# Save uploaded file to a temp path
suffix = os.path.splitext(uploaded.name)[1]
with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
    tmp.write(uploaded.read())
    tmp_path = tmp.name

# ── Process button ─────────────────────────────────────────────────────────────
col_btn, _ = st.columns([1, 4])
with col_btn:
    process = st.button("🎯  Optimize Framing")

if not process:
    st.stop()

# ── Load input ─────────────────────────────────────────────────────────────────
with st.spinner("Reading input file…"):
    input_data = load_input(tmp_path)

is_video = input_data["type"] == "video"

# ── IMAGE PIPELINE ─────────────────────────────────────────────────────────────
if not is_video:
    frame = input_data["frame"]
    src_w, src_h = input_data["width"], input_data["height"]

    with st.spinner("Running ML detection…"):
        det = detect_important_regions(frame)

    with st.spinner("Calculating smart crop…"):
        crop_info = generate_smart_crop(src_w, src_h, det["union_box"], ratio_name)
        score = compute_preservation_score(det["union_box"], crop_info)
        report = generate_report(src_w, src_h, ratio_name, det, crop_info, score)
        report_text = format_report(report)

    # Build visualisation frames
    detection_vis = draw_detections(frame, det)
    crop_vis = draw_crop_box(detection_vis, crop_info)
    final_frame = apply_crop(frame, crop_info)

    # ── Display ────────────────────────────────────────────────────────────────
    st.markdown("## 📽️ Analysis Results")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Original Frame")
        st.image(frame_to_rgb(frame), use_container_width=True)
        st.caption(f"Resolution: {src_w}×{src_h} | AR: {aspect_label(src_w, src_h)}")
    with c2:
        st.markdown("#### ML Detection Overlay")
        st.image(frame_to_rgb(detection_vis), use_container_width=True)
        st.caption(
            f"Faces: {len(det['faces'])} | Objects: {len(det['objects'])} | "
            f"Important regions: {det['count']}"
        )

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### Suggested Crop Box")
        st.image(frame_to_rgb(crop_vis), use_container_width=True)
        st.caption(f"Crop type: {crop_info['crop_type']} | Auto-adjusted: {crop_info['adjusted']}")
    with c4:
        st.markdown(f"#### Final Reframed Output — {ratio_name}")
        st.image(frame_to_rgb(final_frame), use_container_width=True)
        st.caption(f"Resolution: {crop_info['crop_w']}×{crop_info['crop_h']}")

    # Score badge
    score_pct = report["preservation_score_pct"]
    color = "#22c55e" if score_pct >= 90 else "#f59e0b" if score_pct >= 70 else "#ef4444"
    st.markdown(
        f"<div style='text-align:center;margin:1rem 0;'>"
        f"<span class='score-chip' style='background:{color}22;color:{color};border:2px solid {color};'>"
        f"Content Preservation Score: {score_pct}%</span></div>",
        unsafe_allow_html=True,
    )

    # Compliance report
    st.markdown("## 📋 Compliance Report")
    st.markdown(f"<div class='report-box'>{report_text}</div>", unsafe_allow_html=True)

    # Download button — fixed: imencode returns (ok, buffer), not 3 values
    ok, final_enc = cv2.imencode(".jpg", final_frame)
    if ok:
        st.download_button(
            "⬇️  Download Reframed Image",
            data=final_enc.tobytes(),
            file_name="reframed_output.jpg",
            mime="image/jpeg",
        )
    else:
        st.error("Failed to encode output image for download.")

# ── VIDEO PIPELINE ─────────────────────────────────────────────────────────────
else:
    cap = input_data["cap"]
    src_w, src_h = input_data["width"], input_data["height"]
    fps = input_data["fps"] or 24.0
    total = input_data["total_frames"]

    st.info(
        f"Video: **{src_w}×{src_h}** | **{total} frames** @ **{fps:.1f} fps** — "
        f"processing every **{nth_frame}th** frame."
    )

    # Show a preview of the first frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ret, preview = cap.read()
    if ret:
        with st.spinner("Analysing first frame…"):
            det = detect_important_regions(preview)
            crop_info = generate_smart_crop(src_w, src_h, det["union_box"], ratio_name)
            score = compute_preservation_score(det["union_box"], crop_info)
            report = generate_report(src_w, src_h, ratio_name, det, crop_info, score)
            report_text = format_report(report)

        detection_vis = draw_detections(preview, det)
        crop_vis = draw_crop_box(detection_vis, crop_info)
        final_preview = apply_crop(preview, crop_info)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### First Frame — Original")
            st.image(frame_to_rgb(preview), use_container_width=True)
        with c2:
            st.markdown("#### First Frame — Reframed Preview")
            st.image(frame_to_rgb(final_preview), use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            st.markdown("#### ML Detection Overlay")
            st.image(frame_to_rgb(detection_vis), use_container_width=True)
            st.caption(
                f"Faces: {len(det['faces'])} | Objects: {len(det['objects'])} | "
                f"Important regions: {det['count']}"
            )
        with c4:
            st.markdown("#### Suggested Crop Box")
            st.image(frame_to_rgb(crop_vis), use_container_width=True)
            st.caption(f"Crop type: {crop_info['crop_type']} | Auto-adjusted: {crop_info['adjusted']}")

        score_pct = report["preservation_score_pct"]
        color = "#22c55e" if score_pct >= 90 else "#f59e0b" if score_pct >= 70 else "#ef4444"
        st.markdown(
            f"<div style='text-align:center;margin:1rem 0;'>"
            f"<span class='score-chip' style='background:{color}22;color:{color};border:2px solid {color};'>"
            f"Content Preservation Score: {score_pct}%</span></div>",
            unsafe_allow_html=True,
        )
        st.markdown("## 📋 Compliance Report")
        st.markdown(f"<div class='report-box'>{report_text}</div>", unsafe_allow_html=True)

    # Process full video
    st.markdown("### 🎞️ Processing Full Video…")
    progress_bar = st.progress(0)
    status = st.empty()

    def update_progress(p):
        progress_bar.progress(p)
        status.text(f"Processing frames… {int(p * 100)}%")

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    out_path = process_video(
        cap, src_w, src_h, fps, ratio_name, nth_frame, update_progress
    )
    cap.release()
    progress_bar.progress(1.0)
    status.text("✅ Video processing complete!")

    with open(out_path, "rb") as vf:
        st.download_button(
            "⬇️  Download Reframed Video",
            data=vf.read(),
            file_name="reframed_output.mp4",
            mime="video/mp4",
        )

    # Clean up temp video file
    try:
        os.unlink(out_path)
    except Exception:
        pass

# ── Clean up temp input file ───────────────────────────────────────────────────
try:
    os.unlink(tmp_path)
except Exception:
    pass