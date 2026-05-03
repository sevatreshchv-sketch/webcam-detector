# 🎥 Real-Time Webcam AI System

A real-time computer vision system for motion detection, face detection, and automatic video recording.

---

## 🚀 Overview

This project uses a webcam to detect:

- Human faces
- Motion in the scene
- Automatically records video when motion is detected

It simulates a simplified **AI-powered surveillance system**.

---

## 🔥 Features

- 👤 Face detection (Haar Cascade)
- 🟢/🔴 Dynamic bounding boxes (based on motion)
- 🎯 Motion detection (frame differencing)
- 🎥 Automatic video recording
- 📊 FPS counter (real-time performance)
- 👥 People counter
- ⏺ Recording status indicator

---

## 🧠 How It Works

### Face Detection
Uses OpenCV Haar cascades to detect faces in real-time.

### Motion Detection
Frame difference method:
- Compare current frame with previous frame
- Threshold difference
- Detect movement intensity

### Smart Recording
- Starts recording when motion is detected
- Stops automatically when scene is static

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python3 webcam_detector.py
