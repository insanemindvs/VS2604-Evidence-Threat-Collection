import hashlib
import json
import os
import sys
from cryptography.fernet import Fernet

KEY_FILE = "secret.key"
VAULT_DIR = "vault"


def verify_and_decrypt(enc_filename: str):
    enc_path = os.path.join(VAULT_DIR, enc_filename)
    manifest_path = enc_path.replace(".wav.enc", ".manifest.json")

    if not os.path.exists(KEY_FILE):
        print("ERROR: secret.key not found.")
        return
    if not os.path.exists(enc_path) or not os.path.exists(manifest_path):
        print("ERROR: Encrypted file or manifest not found in vault/.")
        return

    with open(KEY_FILE, "rb") as f:
        fernet = Fernet(f.read())

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    with open(enc_path, "rb") as f:
        decrypted_bytes = fernet.decrypt(f.read())

    actual_hash = hashlib.sha256(decrypted_bytes).hexdigest()
    expected_hash = manifest["sha256_original_wav"]

    print(f"Expected SHA-256: {expected_hash}")
    print(f"Actual   SHA-256: {actual_hash}")

    if actual_hash == expected_hash:
        out_name = "decrypted_" + enc_filename.replace(".enc", "")
        with open(out_name, "wb") as f:
            f.write(decrypted_bytes)
        print(f"VERIFIED: Audio is 100% authentic and untampered. Saved to {out_name}")
    else:
        print("WARNING: HASH MISMATCH! File may have been tampered with.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python decrypt_verify.py <evidence_YYYYMMDD_HHMMSS.wav.enc>")
        sys.exit(1)
    verify_and_decrypt(sys.argv[1]) 
