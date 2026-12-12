# VS2604-Evidence-Threat-Collection
Offline, privacy-first desktop audio evidence vault. Combines 527-class acoustic distress detection (MIT AST), Whisper large-v3-turbo STT, and local LLM context analysis (LM Studio) with continuous incident stitching, SHA-256 hashing, and Fernet encryption.

# Audio Evidence Vault

An offline, privacy-first desktop application that passively monitors audio, detects real-world threats and distress using local AI, stitches entire incidents into unbroken recordings, and seals them with SHA-256 hashing and local encryption.

---

## Why I Built This (The Problem)

In high-stakes situations—**college ragging, hostel bullying, workplace retaliation, verbal abuse, or coercion**—victims almost never have time to pull out their phone, unlock it, open a voice recorder, and hit record before the threat is over. Even when they do, standard voice recorders create two major problems:

1. **The "Always-Recording" Privacy Trap:** Recording 8 hours of audio every day eats storage, compromises everyone's privacy, and turns a safety tool into surveillance.
2. **Evidence Fragility:** Raw `.wav` or `.mp3` files sitting unencrypted on a device can be easily deleted by an aggressor, or challenged later for tampering. Under **Section 63 of India's Bharatiya Sakshya Adhiniyam (BSA), 2023**, electronic evidence relies heavily on cryptographic hash values (like SHA-256) captured at the time of creation to prove file integrity.
3. **Why Desktop Instead of Mobile:** Modern mobile OSes aggressively restrict background microphone access (rightfully, to block stalkerware). A desktop-first architecture works reliably in dorm rooms, labs, and offices—while keeping 100% of the processing offline on your own hardware.

This app works like **audio dashcam insurance**: it listens in a rolling memory buffer, automatically deletes benign everyday audio, and only locks, hashes, and encrypts audio when an actual threat or distress event occurs.

---

## Target Use Cases

* **College Ragging & Hostel Intimidation:** Catching calm, overlapping Hindi/Hinglish coercion, group ganging up, checking for CCTV, locking doors, or clearing witnesses out of a room—even when nobody is screaming.
* **Workplace Retaliation & Coercion:** Preserving verbal threats, off-the-record intimidation, or harassment during desk/office conversations.
* **Physical Distress Failsafe:** Automatically locking audio when non-speech distress sounds occur (screaming, adult crying/sobbing, gasping/panting, slaps, or crashes).

---

## How It Works (The Pipeline)

Every 5 seconds, the app evaluates an overlapping 10-second rolling window (zero blind spots between chunks) through three local AI stages:

1. **Stage 1 — Acoustic Distress Scanner (`MIT/ast-finetuned-audioset-10-10-0.4593`):** Scans all 527 AudioSet sound classes to catch non-speech distress (`Screaming`, `Yell`, `Crying, sobbing`, `Whimper`, `Gasp`, `Pant`, `Slap, smack`, `Smash, crash`) without letting generic `Speech` tags crowd them out.
2. **Stage 2 — Indic/Hinglish Speech-to-Text (`faster-whisper` `large-v3-turbo`):** Transcribes Hindi, Hinglish, and English locally on CPU (`int8`) with repetition penalties and hallucination filters.
3. **Stage 3 — Context Reasoning (LM Studio Local LLM):** Feeds the last 60 seconds of rolling conversation history, acoustic tags, and transcripts to a local LLM (e.g., 9B model running on `http://localhost:1234/v1`) to separate real threats and ragging from casual banter, games, or normal room noise.
4. **Continuous Incident Stitching:** The moment a threat triggers (via AI, acoustic distress, volume spike, or the **Manual Lock** button), the app pulls in the **previous 20 seconds (pre-roll)** and records continuously until calm is restored (6 consecutive `SAFE` windows).
5. **Cryptographic Sealing:** Once the incident ends, the app writes one unbroken `.wav` file, computes its **SHA-256 hash**, encrypts it with **Fernet (AES)** into `vault/`, saves a timestamped IST `.manifest.json` timeline, and deletes the raw audio.

---

## Tech Stack

* **GUI & Audio Capture:** Python, Tkinter, `sounddevice`, `numpy`, `scipy`
* **Acoustic Classification:** PyTorch (CPU) + Hugging Face `transformers` (MIT AST)
* **Speech-to-Text:** `faster-whisper` (`large-v3-turbo` / `small` / `base`)
* **Local Reasoning:** OpenAI-compatible local API via **LM Studio**
* **Security & Integrity:** `hashlib` (SHA-256) + `cryptography.fernet`

---

## Setup & Usage

1. **Install dependencies:**
   ```bash
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
   pip install -r requirements.txt
