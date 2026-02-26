# 👁️ Silent Voice (Core Vision Engine)

🏆 **Winner: Good Idea Award ($40,000 NT) - Ministry of Digital Affairs, Taiwan Hackathon (Nov 2024)**

**Silent Voice** is an edge-optimized, real-time sign-language interpretation system. This repository (`silent-voice-eye`) contains the core Computer Vision logic, mathematical models, and kinematic analysis engine that powered the award-winning hackathon submission.

The goal of this project is to bridge the communication gap between hearing-impaired individuals and non-sign speakers by translating physical finger geometry into audible speech in real-time, completely offline.

---

## 🧠 How It Works: The Logic & Model

Unlike heavy, cloud-dependent machine learning models that require constant internet access, this engine uses a lightweight, heuristics-based approach relying on **spatial geometry and kinematic joint analysis**.

### 1. Real-Time Landmark Extraction
We utilize the **MediaPipe Tasks API (Hand Landmarker)** to extract 21 3D spatial coordinates (landmarks) from the user's hand via a standard webcam feed processed by **OpenCV**.

### 2. Kinematic Analysis via Euclidean Distance
Instead of training a black-box neural network classifier, the model uses deterministic mathematical rules. We calculate the Euclidean distance between specific joints to determine finger states:

* **Extension States:** We determine if a finger is extended by comparing the Y-coordinates of the finger tip to its corresponding knuckle.
* **Proximity States:** We calculate the distance between specific points to check for complex gestures. For example, to detect a "folded thumb," the engine checks if the thumb tip is closer to the pinky base than the index base.

### 3. The ASL Dictionary Mapping
By combining these binary states (e.g., *Index=UP, Middle=UP, Thumb=FOLDED*), the engine maps the physical geometry to an expanded American Sign Language (ASL) dictionary. Currently supported signs include:
`A, B, D, F, I, L, V, W, Y`

### 4. Audio Feedback Loop
Once a gesture is locked in, the engine triggers native OS APIs to generate audible speech. A custom "cooldown" mechanism is built-in to prevent the audio engine from stuttering or repeating the same letter infinitely while the user holds the pose.

---

## 🛠️ Tech Stack

* **Python:** Core programming language.
* **OpenCV (`cv2`):** Video capture, frame processing, and UI rendering (drawing landmarks and text).
* **MediaPipe:** Edge-optimized hand tracking and landmark extraction.
* **Math Module:** For calculating Euclidean geometry.
* **Native OS APIs:** For zero-latency audio generation.

---

## 🚀 Installation & Setup

This engine is designed to be lightweight and easy to run on any local machine.

### Prerequisites
Make sure you have Python installed, then install the required dependencies:
```bash
pip install opencv-python mediapipe
