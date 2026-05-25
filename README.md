# 🎬 ML-Based Cinematic Aspect Ratio & Framing Optimizer

## Problem Statement
Theatrical and OTT distribution requires content in specific aspect ratios (2.39:1 Scope, 1.85:1 Flat, 1.90:1 IMAX, 16:9 OTT). Blindly cropping footage destroys composition and cuts off faces or key objects. This tool uses machine learning to detect important visual content and compute a safe, intelligent crop box.

## Why Aspect Ratio Conversion Matters
- DCI-compliant theatrical releases mandate 2.39:1 or 1.85:1
- IMAX deliverables require 1.90:1
- Streaming platforms expect 16:9
- Manual reframing is expensive and time-consuming in post-production

## How ML Helps
1. **YOLOv8n** detects persons and objects, flagging important regions
2. **OpenCV Haar Cascade** detects faces
3. **Spectral Residual Saliency** identifies visually active zones
4. All detections are merged into a union bounding box
5. The crop engine shifts the crop window to keep all important content visible
6. A preservation score quantifies how much important content is retained

## Tech Stack
| Layer | Technology |
|-------|-----------|
| ML Detection | YOLOv8n (Ultralytics), OpenCV DNN |
| Saliency | OpenCV StaticSaliencySpectralResidual |
| Image I/O | OpenCV, Pillow |
| Video I/O | OpenCV VideoCapture / VideoWriter |
| UI | Streamlit |
| Language | Python 3.10+ |

## Installation
```bash
git clone <repo>
cd cinematic_optimizer
pip install -r requirements.txt
```

## Running the App
```bash
streamlit run app.py
```
Then open http://localhost:8501 in your browser.

## Project Structure