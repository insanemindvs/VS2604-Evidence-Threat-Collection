import hashlib
import json
import os
import platform
import queue
import threading
import tkinter as tk
from collections import deque
from datetime import datetime, timedelta, timezone
from tkinter import filedialog, scrolledtext, ttk

import numpy as np
import sounddevice as sd
import torch
from cryptography.fernet import Fernet
from faster_whisper import WhisperModel
from openai import OpenAI
from scipy.io import wavfile
from scipy.signal import resample
from transformers import ASTFeatureExtractor, ASTForAudioClassification

# ================= CONFIGURATION ================= 
SAMPLE_RATE = 16000
WINDOW_SECONDS = 10          # Analysis window (matches AST native 10s)
STEP_SECONDS = 5             # Live mic evaluates every 5s (50% overlap, zero blind spots)
SILENCE_RMS_THRESHOLD = 100  # Skip dead silence
SHOUT_RMS_THRESHOLD = 3500   # Loud raw volume failsafe
LM_STUDIO_URL = "http://localhost:1234/v1"
AST_MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"

# Incident stitching settings
PRE_ROLL_SECONDS = 20        # Capture 20s BEFORE the first trigger
COOLDOWN_SAFE_WINDOWS = 6    # Hold through 60s of lulls so multi-part confrontations stay unbroken

WHISPER_MODELS = [
    ("large-v3-turbo (Best Hindi/Hinglish ~1.6GB)", "deepdml/faster-whisper-large-v3-turbo-ct2"),
    ("small (Lighter / Faster ~500MB)", "small"),
    ("base (Fastest / Weak Hindi ~140MB)", "base"),
]

LANGUAGE_OPTIONS = [
    ("Hindi / Hinglish (hi)", "hi"),
    ("Auto-Detect", None),
    ("English (en)", "en"),
    ("Marathi (mr)", "mr"),
    ("Tamil (ta)", "ta"),
    ("Telugu (te)", "te"),
    ("Bengali (bn)", "bn"),
]

# Adult distress acoustic keywords (removed 'baby cry' so infants don't auto-lock)
DISTRESS_KEYWORDS = (
    "scream",
    "shout",
    "yell",
    "bellow",
    "crying",
    "sobbing",
    "whimper",
    "wail",
    "gasp",
    "pant",
    "slap",
    "whack",
    "smash",
    "shatter",
    "gunshot",
    "battle cry",
)

# Only relevant physical/environmental cues are passed to LM Studio (no farm animals/birds)
CONTEXT_KEYWORDS = (
    "baby cry",
    "groan",
    "grunt",
    "run",
    "footstep",
    "breathing",
    "wheeze",
    "whisper",
    "sigh",
    "door",
    "slam",
    "lock",
    "breaking",
    "thump",
    "thud",
    "glass",
    "siren",
    "alarm",
    "crowd",
    "chatter",
)

SINGLE_DISTRESS_LOCK = 0.14   # Auto-lock if any single adult distress label >= 14%
CLUSTER_DISTRESS_LOCK = 0.22  # Auto-lock if combined adult distress labels >= 22%
SURFACE_THRESHOLD = 0.05      # Show distress tags >= 5%
CONTEXT_THRESHOLD = 0.18      # Show relevant physical context tags >= 18%

VAULT_DIR = "vault"
TEMP_DIR = "temp_audio"
KEY_FILE = "secret.key"

os.makedirs(VAULT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)


# ================= SECURITY HELPERS =================
def load_or_create_key() -> bytes:
    if not os.path.exists(KEY_FILE):
        key = Fernet.generate_key()
        with open(KEY_FILE, "wb") as f:
            f.write(key)
    with open(KEY_FILE, "rb") as f:
        return f.read()


def get_ist_timestamp() -> str:
    ist = timezone(timedelta(hours=5, minutes=30))
    return datetime.now(ist).isoformat()


def hash_encrypt_and_store_incident(
    audio_int16: np.ndarray,
    trigger_summary: str,
    started_at_ist: str,
    timeline: list[dict],
):
    """Writes ONE unbroken WAV for the full incident, SHA-256 hashes it, encrypts it, deletes raw."""
    key = load_or_create_key()
    fernet = Fernet(key)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    temp_wav = os.path.join(TEMP_DIR, f"incident_{stamp}.wav")
    wavfile.write(temp_wav, SAMPLE_RATE, audio_int16)

    try:
        with open(temp_wav, "rb") as f:
            raw_bytes = f.read()
    finally:
        if os.path.exists(temp_wav):
            os.remove(temp_wav)

    sha256_hash = hashlib.sha256(raw_bytes).hexdigest()
    encrypted_bytes = fernet.encrypt(raw_bytes)

    enc_filename = f"evidence_{stamp}_incident.wav.enc"
    manifest_filename = f"evidence_{stamp}_incident.manifest.json"

    enc_path = os.path.join(VAULT_DIR, enc_filename)
    manifest_path = os.path.join(VAULT_DIR, manifest_filename)

    with open(enc_path, "wb") as f:
        f.write(encrypted_bytes)

    manifest = {
        "evidence_file": enc_filename,
        "sha256_original_wav": sha256_hash,
        "duration_seconds": round(len(audio_int16) / SAMPLE_RATE, 2),
        "incident_started_ist": started_at_ist,
        "incident_sealed_ist": get_ist_timestamp(),
        "device_name": platform.node(),
        "os_info": platform.platform(),
        "triggers": trigger_summary,
        "timeline": timeline,
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return enc_filename, sha256_hash


# ================= AUDIO PREP HELPERS =================
def normalize_for_ast(audio_int16: np.ndarray) -> np.ndarray:
    audio_float = audio_int16.astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(audio_float)))
    if peak > 0.005:
        gain = min(0.85 / peak, 8.0)
        audio_float = np.clip(audio_float * gain, -1.0, 1.0)
    return audio_float


def normalize_for_whisper(audio_int16: np.ndarray) -> np.ndarray:
    audio_float = audio_int16.astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(audio_float)))
    if peak > 0.01:
        gain = min(0.85 / peak, 2.5)
        audio_float = np.clip(audio_float * gain, -1.0, 1.0)
    return audio_float


def tile_to_length(audio_float: np.ndarray, target_len: int) -> np.ndarray:
    if len(audio_float) >= target_len:
        return audio_float[:target_len]
    if len(audio_float) == 0:
        return np.zeros(target_len, dtype=np.float32)
    reps = int(np.ceil(target_len / len(audio_float)))
    return np.tile(audio_float, reps)[:target_len]


def format_tags(tags: list[tuple[str, float]]) -> str:
    if not tags:
        return "(none)"
    return ", ".join(f"{label} ({int(score * 100)}%)" for label, score in tags)


# ================= AI ANALYSIS (LM STUDIO) =================
def check_threat_with_lm_studio(
    context_history: list[str],
    distress_summary: str,
    context_summary: str,
    current_transcript: str,
) -> tuple[bool, str]:
    client = OpenAI(base_url=LM_STUDIO_URL, api_key="lm-studio")
    models = client.models.list()
    if not models.data:
        raise RuntimeError("No model loaded in LM Studio. Load a model and start the server.")
    model_id = models.data[0].id

    history_block = "\n".join(f"- {line}" for line in context_history) if context_history else "(none)"
    speech_text = current_transcript if current_transcript else "(no clear speech)"

    system_prompt = (
        "You are an Indian personal-safety evidence classifier specializing in college ragging, "
        "hostel bullying, workplace retaliation, verbal/domestic abuse, and physical assault. "
        "Transcripts may be in Hindi (Devanagari), Hinglish, English, or other Indian languages.\n\n"
        "Flag THREAT if there is credible evidence of ANY of the following (even in a calm voice):\n"
        "1. Explicit or veiled threats, coercion, extortion, or workplace retaliation.\n"
        "2. Group intimidation / college ragging: seniors ganging up on a junior, policing tone "
        "('awaaz dheere', 'attitude kyun dikha raha hai', 'tameez nahi hai'), abusive profanity directed at someone.\n"
        "3. Premeditated assault or hiding evidence: checking for/avoiding CCTV cameras, closing/locking doors or labs, "
        "ordering someone to slap/hit ('chaanta', 'thappad', 'maar'), or clearing witnesses/juniors out of a room ('bahar jao').\n"
        "4. Victim distress or physical violence: adult crying/sobbing with pleading, screaming, slaps, crashes, or panicked running/gasping.\n\n"
        "Flag SAFE for normal everyday situations: a baby crying by itself without adult conflict, "
        "friendly banter/jokes, sports/games, TV/movie dialogue, or ordinary classroom/office chatter.\n"
        "Reply in ENGLISH starting with EXACTLY 'THREAT:' or 'SAFE:' followed by a concise one-sentence reason."
    )

    user_prompt = (
        f"Recent conversation history (oldest to newest):\n{history_block}\n\n"
        f"Newest window:\n"
        f"Distress Sounds: {distress_summary}\n"
        f"Physical Context Sounds: {context_summary}\n"
        f"Transcript: {speech_text}"
    )

    response = client.chat.completions.create(
        model=model_id,
        temperature=0.1,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    verdict = response.choices[0].message.content.strip()
    is_threat = verdict.upper().startswith("THREAT")
    return is_threat, verdict


# ================= DESKTOP GUI APP =================
class EvidenceVaultApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Audio Evidence Vault (Indic STT + Acoustics + Continuous Incident Stitching)")
        self.root.geometry("820x600")

        self.monitoring = False
        self.testing_file = False
        self.manual_lock_armed = False

        self.ast_extractor = None
        self.ast_model = None
        self.whisper_model = None
        self.loaded_whisper_id = None

        self.recent_windows = deque(maxlen=6)  # 60s rolling context memory

        # Continuous incident state
        self.pre_roll_chunks = deque(maxlen=4)
        self.incident_active = False
        self.incident_chunks = []
        self.incident_timeline = []
        self.incident_triggers = set()
        self.incident_started_ist = ""
        self.incident_safe_streak = 0

        # Audio stream state
        self.stream = None
        self.raw_audio_queue = queue.Queue()
        self.analysis_queue = queue.Queue(maxsize=4)
        self.rolling_buffer = np.zeros(0, dtype=np.int16)

        # Status bar
        self.status_label = tk.Label(root, text="Status: IDLE", font=("Arial", 13, "bold"), fg="gray")
        self.status_label.pack(pady=8)

        # Settings panel (Mic + Whisper Model + Language)
        cfg_frame = tk.Frame(root)
        cfg_frame.pack(pady=4, fill=tk.X, padx=14)

        # Row 0: Mic
        tk.Label(cfg_frame, text="Microphone:", font=("Arial", 9, "bold")).grid(row=0, column=0, sticky="w", padx=4, pady=2)
        self.input_devices = self.get_input_devices()
        self.mic_dropdown = ttk.Combobox(
            cfg_frame, values=[d[1] for d in self.input_devices], width=62, state="readonly"
        )
        if self.input_devices:
            self.mic_dropdown.current(0)
        self.mic_dropdown.grid(row=0, column=1, columnspan=3, sticky="w", padx=4, pady=2)

        # Row 1: Whisper model + Language
        tk.Label(cfg_frame, text="STT Model:", font=("Arial", 9, "bold")).grid(row=1, column=0, sticky="w", padx=4, pady=2)
        self.model_dropdown = ttk.Combobox(
            cfg_frame, values=[m[0] for m in WHISPER_MODELS], width=36, state="readonly"
        )
        self.model_dropdown.current(0)  # Default: large-v3-turbo
        self.model_dropdown.grid(row=1, column=1, sticky="w", padx=4, pady=2)

        tk.Label(cfg_frame, text="Language:", font=("Arial", 9, "bold")).grid(row=1, column=2, sticky="w", padx=8, pady=2)
        self.lang_dropdown = ttk.Combobox(
            cfg_frame, values=[l[0] for l in LANGUAGE_OPTIONS], width=20, state="readonly"
        )
        self.lang_dropdown.current(0)  # Default: Hindi / Hinglish (hi)
        self.lang_dropdown.grid(row=1, column=3, sticky="w", padx=4, pady=2)

        # Control buttons
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=8)

        self.toggle_btn = tk.Button(
            btn_frame, text="Start Monitoring", width=18, height=2, bg="#2e7d32", fg="white",
            font=("Arial", 10, "bold"), command=self.toggle_monitoring
        )
        self.toggle_btn.grid(row=0, column=0, padx=6)

        self.manual_btn = tk.Button(
            btn_frame, text="MANUAL LOCK INCIDENT", width=21, height=2, bg="#c62828", fg="white",
            font=("Arial", 10, "bold"), command=self.trigger_manual_lock
        )
        self.manual_btn.grid(row=0, column=1, padx=6)

        self.test_file_btn = tk.Button(
            btn_frame, text="Test .WAV File", width=16, height=2, bg="#1565c0", fg="white",
            font=("Arial", 10, "bold"), command=self.test_wav_file
        )
        self.test_file_btn.grid(row=0, column=2, padx=6)

        # Live log box
        self.log_box = scrolledtext.ScrolledText(root, width=98, height=24, state="disabled", font=("Consolas", 9))
        self.log_box.pack(padx=12, pady=8, fill=tk.BOTH, expand=True)

        self.log("Ready. Upgraded to Whisper large-v3-turbo (transcribe mode) + Continuous Incident Stitching.")
        self.log("First run with large-v3-turbo downloads ~1.6 GB once. Keep LM Studio running on http://localhost:1234.")

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def get_input_devices(self) -> list[tuple[int | None, str]]:
        devices = [(None, "System Default Microphone")]
        try:
            for idx, dev in enumerate(sd.query_devices()):
                if dev["max_input_channels"] > 0:
                    devices.append((idx, f"[{idx}] {dev['name']}"))
        except Exception:
            pass
        return devices

    def get_selected_device_index(self) -> int | None:
        sel = self.mic_dropdown.current()
        return self.input_devices[sel][0] if 0 <= sel < len(self.input_devices) else None

    def get_selected_whisper_id(self) -> str:
        sel = self.model_dropdown.current()
        return WHISPER_MODELS[sel][1] if 0 <= sel < len(WHISPER_MODELS) else WHISPER_MODELS[0][1]

    def get_selected_language(self) -> str | None:
        sel = self.lang_dropdown.current()
        return LANGUAGE_OPTIONS[sel][1] if 0 <= sel < len(LANGUAGE_OPTIONS) else "hi"

    def log(self, message: str):
        timestamp = datetime.now().strftime("%H:%M:%S")
        def _append():
            self.log_box.configure(state="normal")
            self.log_box.insert(tk.END, f"[{timestamp}] {message}\n")
            self.log_box.see(tk.END)
            self.log_box.configure(state="disabled")
        self.root.after(0, _append)

    def set_status(self, text: str, color: str):
        self.root.after(0, lambda: self.status_label.config(text=f"Status: {text}", fg=color))

    def set_controls_locked(self, locked: bool):
        state = "disabled" if locked else "readonly"
        self.root.after(0, lambda: self.mic_dropdown.config(state=state))
        self.root.after(0, lambda: self.model_dropdown.config(state=state))
        self.root.after(0, lambda: self.lang_dropdown.config(state=state))

    def reset_incident_state(self, pre_roll_maxlen: int):
        self.incidents_sealed_count = 0
        self.pre_roll_chunks = deque(maxlen=pre_roll_maxlen)
        self.recent_windows.clear()
        self.incident_active = False
        self.incident_chunks = []
        self.incident_timeline = []
        self.incident_triggers = set()
        self.incident_started_ist = ""
        self.incident_safe_streak = 0
        self.manual_lock_armed = False

    def ensure_models_loaded(self):
        if self.ast_model is None:
            self.set_status("LOADING ACOUSTIC CLASSIFIER (AST)...", "blue")
            self.log("Loading MIT AST acoustic model...")
            self.ast_extractor = ASTFeatureExtractor.from_pretrained(AST_MODEL_NAME)
            self.ast_model = ASTForAudioClassification.from_pretrained(AST_MODEL_NAME)
            self.ast_model.eval()
            self.log("AST loaded (527 sound classes ready).")

        target_whisper = self.get_selected_whisper_id()
        if self.whisper_model is None or self.loaded_whisper_id != target_whisper:
            self.set_status(f"LOADING WHISPER ({target_whisper})...", "blue")
            self.log(f"Loading faster-whisper '{target_whisper}' on CPU (int8)... First run downloads weights.")
            self.whisper_model = WhisperModel(
                target_whisper,
                device="cpu",
                compute_type="int8",
                cpu_threads=max(4, os.cpu_count() or 4),
            )
            self.loaded_whisper_id = target_whisper
            self.log(f"Whisper '{target_whisper}' loaded and ready.")

    def toggle_monitoring(self):
        if self.testing_file:
            self.log("Wait for the current .WAV file test to finish first.")
            return
        if not self.monitoring:
            self.monitoring = True
            self.toggle_btn.config(text="Stop Monitoring", bg="#555555")
            self.set_controls_locked(True)
            threading.Thread(target=self.start_pipeline, daemon=True).start()
        else:
            self.stop_monitoring()

    def stop_monitoring(self):
        self.monitoring = False
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self.root.after(0, lambda: self.toggle_btn.config(text="Start Monitoring", bg="#2e7d32"))
        self.set_controls_locked(False)
        self.set_status("IDLE", "gray")
        self.log("Monitoring stopped.")

    def on_close(self):
        self.stop_monitoring()
        if self.incident_active:
            self.finalize_incident("App Closed")
        self.root.destroy()

    def trigger_manual_lock(self):
        if not self.monitoring:
            self.log("Start monitoring first before pressing Manual Lock.")
            return
        self.manual_lock_armed = True
        self.log("MANUAL LOCK ARMED: Latching incident recording on current rolling buffer...")

    def start_pipeline(self):
        try:
            self.ensure_models_loaded()
            if not self.monitoring:
                return

            self.reset_incident_state(pre_roll_maxlen=max(1, PRE_ROLL_SECONDS // STEP_SECONDS))
            self.rolling_buffer = np.zeros(0, dtype=np.int16)

            while not self.raw_audio_queue.empty():
                self.raw_audio_queue.get_nowait()
            while not self.analysis_queue.empty():
                self.analysis_queue.get_nowait()

            device_idx = self.get_selected_device_index()
            self.log(f"Listening continuously (10s window, 5s step, {PRE_ROLL_SECONDS}s pre-roll incident stitching)...")
            self.set_status("LISTENING (LIVE ROLLING BUFFER)...", "red")

            def audio_callback(indata, frames, time_info, status):
                if self.monitoring:
                    self.raw_audio_queue.put(indata[:, 0].copy())

            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                device=device_idx,
                blocksize=int(SAMPLE_RATE * 0.5),
                callback=audio_callback,
            )
            self.stream.start()

            threading.Thread(target=self.buffer_collector_loop, daemon=True).start()
            threading.Thread(target=self.analysis_worker_loop, daemon=True).start()

        except Exception as e:
            self.log(f"STARTUP ERROR: {type(e).__name__}: {e}")
            self.stop_monitoring()

    def buffer_collector_loop(self):
        window_samples = WINDOW_SECONDS * SAMPLE_RATE
        step_samples = STEP_SECONDS * SAMPLE_RATE
        pending_step = np.zeros(0, dtype=np.int16)

        while self.monitoring:
            try:
                block = self.raw_audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            pending_step = np.concatenate([pending_step, block])
            if len(pending_step) >= step_samples:
                new_step = pending_step[:step_samples]
                pending_step = pending_step[step_samples:]

                self.rolling_buffer = np.concatenate([self.rolling_buffer, new_step])
                if len(self.rolling_buffer) > window_samples:
                    self.rolling_buffer = self.rolling_buffer[-window_samples:]

                manual = self.manual_lock_armed
                self.manual_lock_armed = False

                snapshot = self.rolling_buffer.copy()
                if self.analysis_queue.full() and not manual and not self.incident_active:
                    try:
                        self.analysis_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.analysis_queue.put((snapshot, new_step, manual))

    def analysis_worker_loop(self):
        while self.monitoring or not self.analysis_queue.empty():
            try:
                analysis_audio, new_audio, manual = self.analysis_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.process_window(analysis_audio, new_audio, manual=manual, source_label="Mic")
                if self.monitoring:
                    if self.incident_active:
                        self.set_status("RECORDING ACTIVE INCIDENT...", "#b71c1c")
                    else:
                        self.set_status("LISTENING (LIVE ROLLING BUFFER)...", "red")
            except Exception as e:
                self.log(f"ANALYSIS ERROR: {type(e).__name__}: {e}")

        # Seal any active incident cleanly when monitoring stops
        if self.incident_active:
            self.finalize_incident("Monitoring Stopped")

    def test_wav_file(self):
        if self.monitoring or self.testing_file:
            self.log("Stop live monitoring (or wait for current test) before testing a file.")
            return
        path = filedialog.askopenfilename(
            title="Select a .WAV file to test directly",
            filetypes=[("WAV audio files", "*.wav")],
        )
        if not path:
            return
        self.testing_file = True
        self.set_controls_locked(True)
        threading.Thread(target=self._run_wav_file_test, args=(path,), daemon=True).start()

    def _run_wav_file_test(self, path: str):
        try:
            self.ensure_models_loaded()
            self.reset_incident_state(pre_roll_maxlen=max(1, PRE_ROLL_SECONDS // WINDOW_SECONDS))
            self.log(f"=== Testing file directly: {os.path.basename(path)} ===")

            sr, data = wavfile.read(path)

            # Normalize dtype FIRST, then convert stereo -> mono
            if data.dtype == np.int16:
                f32 = data.astype(np.float32) / 32768.0
            elif data.dtype == np.int32:
                f32 = data.astype(np.float32) / 2147483648.0
            elif data.dtype == np.uint8:
                f32 = (data.astype(np.float32) - 128.0) / 128.0
            else:
                f32 = data.astype(np.float32)

            if f32.ndim > 1:
                f32 = f32.mean(axis=1)

            f32 = np.clip(f32, -1.0, 1.0)
            if sr != SAMPLE_RATE:
                target_len = int(len(f32) * SAMPLE_RATE / sr)
                f32 = resample(f32, target_len).astype(np.float32)

            audio_int16 = np.clip(f32 * 32768.0, -32768, 32767).astype(np.int16)

            chunk_len = WINDOW_SECONDS * SAMPLE_RATE
            for start in range(0, max(1, len(audio_int16)), chunk_len):
                segment = audio_int16[start : start + chunk_len]
                if len(segment) < SAMPLE_RATE:
                    continue
                self.process_window(segment, segment, manual=False, source_label=f"File@{start // SAMPLE_RATE}s")

            # Seal any ongoing incident at the end of the file
            # Seal any ongoing incident at the end of the file
            if self.incident_active:
                self.finalize_incident("End of Audio File")

            if self.incidents_sealed_count > 0:
                self.log(f"=== File test complete: {self.incidents_sealed_count} incident(s) sealed in vault/. ===")
            else:
                self.log("=== File test complete: No threat incident detected. ===")

        except Exception as e:
            self.log(f"FILE TEST ERROR: {type(e).__name__}: {e}")
        finally:
            self.testing_file = False
            self.set_controls_locked(False)
            self.set_status("IDLE", "gray")

    def classify_acoustics(self, audio_float: np.ndarray):
        target_len = WINDOW_SECONDS * SAMPLE_RATE
        views = [tile_to_length(audio_float, target_len)]

        if len(audio_float) > 5 * SAMPLE_RATE:
            newest_5s = audio_float[-5 * SAMPLE_RATE :]
            views.append(tile_to_length(newest_5s, target_len))

        peak_probs = None
        for view in views:
            inputs = self.ast_extractor(view, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            with torch.no_grad():
                logits = self.ast_model(**inputs).logits
            probs = torch.sigmoid(logits)[0]
            peak_probs = probs if peak_probs is None else torch.maximum(peak_probs, probs)

        probs_list = peak_probs.tolist()
        id2label = self.ast_model.config.id2label

        distress_tags = []
        context_tags = []
        baby_cry_score = 0.0

        for idx, score in enumerate(probs_list):
            label = id2label[idx]
            lower = label.lower()

            if "baby cry" in lower:
                baby_cry_score = max(baby_cry_score, score)

            if score >= SURFACE_THRESHOLD and any(k in lower for k in DISTRESS_KEYWORDS):
                distress_tags.append((label, score))
            elif score >= CONTEXT_THRESHOLD and any(k in lower for k in CONTEXT_KEYWORDS):
                context_tags.append((label, score))

        # Suppress adult 'Crying, sobbing' auto-lock when it's actually a baby crying
        suppress_crying_lock = baby_cry_score >= 0.20
        if suppress_crying_lock:
            distress_tags = [(l, s) for l, s in distress_tags if "crying" not in l.lower() and "sobbing" not in l.lower()]

        distress_tags.sort(key=lambda x: x[1], reverse=True)
        context_tags.sort(key=lambda x: x[1], reverse=True)
        cluster_score = sum(score for _, score in distress_tags)

        return distress_tags[:5], context_tags[:5], cluster_score

    def finalize_incident(self, close_reason: str):
        if not self.incident_active or not self.incident_chunks:
            self.incident_active = False
            self.incidents_sealed_count += 1
            return

        full_audio = np.concatenate(self.incident_chunks)
        dur = len(full_audio) / SAMPLE_RATE
        trigger_summary = " + ".join(sorted(self.incident_triggers)) or "Incident Trigger"

        enc_name, file_hash = hash_encrypt_and_store_incident(
            full_audio, trigger_summary, self.incident_started_ist, self.incident_timeline
        )
        self.log("------------------------------------------------------------")
        self.log(f"INCIDENT SEALED ({close_reason}) | Total Duration: {dur:.1f}s")
        self.log(f"LOCKED & ENCRYPTED -> vault/{enc_name}")
        self.log(f"Triggers: {trigger_summary}")
        self.log(f"SHA-256:  {file_hash}")
        self.log("------------------------------------------------------------")

        self.incident_active = False
        self.incident_chunks = []
        self.incident_timeline = []
        self.incident_triggers = set()
        self.incident_started_ist = ""
        self.incident_safe_streak = 0
        self.pre_roll_chunks.clear()

    def process_window(self, analysis_audio: np.ndarray, new_audio: np.ndarray, manual: bool, source_label: str):
        dur = len(analysis_audio) / SAMPLE_RATE
        rms = float(np.sqrt(np.mean(analysis_audio.astype(np.float32) ** 2)))
        self.log(f"[{source_label}] {dur:.1f}s | RMS: {rms:.1f}")

        if rms < SILENCE_RMS_THRESHOLD and not manual:
            self.log("Silence / low ambient noise.")
            self.update_incident_state(
                triggered=False,
                reasons=[],
                new_audio=new_audio,
                window_record={"source": source_label, "status": "silence"},
            )
            return

        # Stage 1: Acoustic Event Classification (AST)
        self.set_status("SCANNING ACOUSTICS (AST)...", "teal")
        ast_audio = normalize_for_ast(analysis_audio)
        distress_tags, context_tags, cluster_score = self.classify_acoustics(ast_audio)
        distress_summary = format_tags(distress_tags)
        context_summary = format_tags(context_tags)

        if distress_tags:
            self.log(f"Distress Acoustics (cluster {int(cluster_score * 100)}%): {distress_summary}")
        if context_tags:
            self.log(f"Physical Context: {context_summary}")

        # Stage 2: Native Indic / Multilingual Transcription (NO task="translate")
        self.set_status("TRANSCRIBING SPEECH...", "blue")
        whisper_audio = normalize_for_whisper(analysis_audio)
        selected_lang = self.get_selected_language()

        segments, info = self.whisper_model.transcribe(
            whisper_audio,
            task="transcribe",
            language=selected_lang,
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
        )
        valid_segments = [
            seg.text.strip()
            for seg in segments
            if seg.no_speech_prob < 0.65
            and seg.avg_logprob > -1.35
            and seg.compression_ratio < 2.2
        ]
        transcript = " ".join(valid_segments).strip()
        detected_lang = info.language if transcript else "none"
        self.log(f"STT [{detected_lang}]: {transcript if transcript else '(no clear speech)'}")

        # Stage 3: Acoustic & Manual Failsafe Triggers
        triggered = False
        reasons = []
        ai_verdict = "N/A"

        if manual:
            triggered = True
            reasons.append("Manual User Trigger")
        if rms >= SHOUT_RMS_THRESHOLD:
            triggered = True
            reasons.append(f"Volume Spike (RMS {rms:.1f})")

        top_single_hits = [
            f"{lbl} ({int(sc * 100)}%)" for lbl, sc in distress_tags if sc >= SINGLE_DISTRESS_LOCK
        ]
        if top_single_hits:
            triggered = True
            reasons.append("Acoustic Distress: " + ", ".join(top_single_hits))
        elif cluster_score >= CLUSTER_DISTRESS_LOCK:
            triggered = True
            reasons.append(f"Distress Cluster ({int(cluster_score * 100)}%)")

        # Stage 4: LM Studio Context Classifier (reads Hindi/Hinglish/English natively)
        if (transcript or distress_tags or context_tags) and not manual:
            self.set_status("ANALYZING CONTEXT (LM STUDIO)...", "purple")
            try:
                is_threat, ai_verdict = check_threat_with_lm_studio(
                    list(self.recent_windows), distress_summary, context_summary, transcript
                )
                self.log(f"LM Studio -> {ai_verdict}")
                if is_threat:
                    triggered = True
                    reasons.append("AI Context Threat")
            except Exception as e:
                self.log(f"LM Studio Error: {e}")

        self.recent_windows.append(
            f"[{source_label}] Distress: {distress_summary} | Context: {context_summary} | Speech: {transcript or '(none)'}"
        )

        window_record = {
            "source": source_label,
            "timestamp_ist": get_ist_timestamp(),
            "detected_language": detected_lang,
            "distress_acoustics": [{"sound": l, "conf": round(s, 3)} for l, s in distress_tags],
            "context_acoustics": [{"sound": l, "conf": round(s, 3)} for l, s in context_tags],
            "transcript": transcript,
            "ai_verdict": ai_verdict,
            "triggered": triggered,
        }

        # Stage 5: Update Continuous Incident Stitcher
        self.update_incident_state(triggered, reasons, new_audio, window_record)

    def update_incident_state(self, triggered: bool, reasons: list[str], new_audio: np.ndarray, window_record: dict):
        if triggered:
            if not self.incident_active:
                self.incident_active = True
                self.incident_started_ist = get_ist_timestamp()
                self.incident_chunks = list(self.pre_roll_chunks) + [new_audio]
                self.incident_timeline = [window_record]
                self.incident_triggers = set(reasons)
                self.incident_safe_streak = 0
                pre_sec = sum(len(c) for c in self.pre_roll_chunks) / SAMPLE_RATE
                self.log(f">>> INCIDENT LATCHED (+{pre_sec:.0f}s pre-roll). Recording continuously until calm...")
            else:
                self.incident_chunks.append(new_audio)
                self.incident_timeline.append(window_record)
                self.incident_triggers.update(reasons)
                self.incident_safe_streak = 0
                total_sec = sum(len(c) for c in self.incident_chunks) / SAMPLE_RATE
                self.log(f">>> Incident ongoing ({total_sec:.0f}s captured so far)...")
        else:
            if self.incident_active:
                self.incident_chunks.append(new_audio)
                self.incident_timeline.append(window_record)
                self.incident_safe_streak += 1
                self.log(f">>> Incident cooldown ({self.incident_safe_streak}/{COOLDOWN_SAFE_WINDOWS} safe windows)...")
                if self.incident_safe_streak >= COOLDOWN_SAFE_WINDOWS:
                    self.finalize_incident("Calm Restored")
            else:
                self.pre_roll_chunks.append(new_audio)
                self.log("Window SAFE. Retained only in temporary 20s pre-roll buffer.")


if __name__ == "__main__":
    root = tk.Tk()
    app = EvidenceVaultApp(root)
    root.mainloop()
