# Audio Evidence Vault (Experimental Prototype)

> **Disclaimer -  Thought Experiment Only**  
> This repository is a **technical thought experiment and proof-of-concept**, **not** an official release or production-ready tool for real-world safety or legal use. Local AI models (especially small/quantized STT and LLMs) can miss real threats, misinterpret accents/Hinglish, or produce false positives. Do not rely on this prototype for personal safety, emergency response, or formal legal evidence.

An offline, privacy-first desktop prototype exploring how local AI can passively monitor audio, detect threats and distress, stitch incidents into unbroken recordings, and seal them with SHA-256 hashing and local encryption.

---

## Why I Built This (The Thought Experiment)

This project explores a specific design problem: in high-stakes situations - such as **college ragging, hostel bullying, workplace retaliation, verbal abuse, or coercion** - a person rarely has time to unlock a phone and start a voice recorder before an incident is over. Standard recording apps also run into three structural walls:

1. **The "Always-Recording" Privacy Trap:** Recording hours of audio continuously consumes storage, compromises everyone's privacy, and turns a safety concept into mass surveillance.
2. **Evidence Fragility:** Raw `.wav` or `.mp3` files sitting unencrypted on a device can be easily deleted or challenged for tampering. Under **Section 63 of India's Bharatiya Sakshya Adhiniyam (BSA), 2023**, electronic evidence relies on cryptographic hash values (like SHA-256) captured at the time of creation to demonstrate integrity.
3. **Why Desktop Instead of Mobile:** Modern mobile OSes strictly limit background microphone access to prevent stalkerware. A desktop-first prototype lets us test an "audio dashcam" architecture locally on a laptop without cloud dependencies.

The experiment tests whether a **rolling memory buffer** - which auto-deletes benign audio and only locks, hashes, and encrypts audio when local AI detects a threat - can balance privacy with evidence capture.

---

## Explored Use Cases

* **College Ragging & Hostel Intimidation:** Testing whether local models can catch calm, overlapping Hindi/Hinglish coercion, group ganging up, checking for CCTV, locking doors, or clearing witnesses out of a room - even when nobody is screaming.
* **Workplace Retaliation & Coercion:** Detecting verbal threats, off-the-record intimidation, or harassment during desk/office conversations.
* **Physical Distress Failsafe:** Catching non-speech distress sounds (screaming, adult crying/sobbing, gasping/panting, slaps, or crashes).

---

## How the Prototype Works (The Pipeline)

Every 5 seconds, the app evaluates an overlapping 10-second rolling window (zero blind spots between chunks) through three local AI stages:

1. **Stage 1  -  Acoustic Distress Scanner (`MIT/ast-finetuned-audioset-10-10-0.4593`):** Scans all 527 AudioSet sound classes for non-speech distress (`Screaming`, `Yell`, `Crying, sobbing`, `Whimper`, `Gasp`, `Pant`, `Slap, smack`, `Smash, crash`).
2. **Stage 2  -  Indic/Hinglish Speech-to-Text (`faster-whisper` `large-v3-turbo`):** Transcribes Hindi, Hinglish, and English locally on CPU (`int8`) with repetition penalties and hallucination filters.
3. **Stage 3  -  Context Reasoning (LM Studio Local LLM):** Feeds the last 60 seconds of rolling conversation history, acoustic tags, and transcripts to a local LLM (e.g., 9B model running on `http://localhost:1234/v1`) to separate threats/ragging from casual banter, games, or normal room noise.
4. **Continuous Incident Stitching:** When a threat triggers (via AI, acoustic distress, volume spike, or the **Manual Lock** button), the app pulls in the **previous 20 seconds (pre-roll)** and records continuously until calm is restored (6 consecutive `SAFE` windows).
5. **Cryptographic Sealing:** Once the incident ends, the app writes one unbroken `.wav` file, computes its **SHA-256 hash**, encrypts it with **Fernet (AES)** into `vault/`, saves a timestamped IST `.manifest.json` timeline, and deletes the raw audio.

---

## Tech Stack

* **GUI & Audio Capture:** Python, Tkinter, `sounddevice`, `numpy`, `scipy`
* **Acoustic Classification:** PyTorch (CPU) + Hugging Face `transformers` (MIT AST)
* **Speech-to-Text:** `faster-whisper` (`large-v3-turbo` / `small` / `base`)
* **Local Reasoning:** OpenAI-compatible local API via **LM Studio**
* **Security & Integrity:** `hashlib` (SHA-256) + `cryptography.fernet`

---

## Local Setup (For Testing & Experimentation)

1. **Install dependencies:**
   ```bash
   python - m venv venv
   .\venv\Scripts\Activate.ps1
   pip install torch - -index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
   pip install - r requirements.txt
