# VisionAssist — Real-time Object Detection & Speech Guidance (2025)

Lightweight assistive system that uses YOLOv8-nano + OpenCV for real-time object detection and `pyttsx3` for offline audio feedback — built to help low-vision users recognize surrounding objects and obstacles.

## Features
- Real-time detection using YOLOv8-nano (`ultralytics`).
- Offline Text-to-Speech (pyttsx3) for immediate spoken feedback.
- Simple obstacle awareness heuristic (based on bounding-box size).
- Debounce logic to avoid repetitive speech.
- Easy to run on a mid-range laptop with CPU (no GPU required; GPU optional).

## Quickstart

1. Create & activate virtual environment:
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
