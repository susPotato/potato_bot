# test_ui.py

"""
Simple text UI for testing the ReazonSpeech Zipformer STT demo.
Run with: `uv run testing_bench/test_ui.py`
"""

import signal
if not hasattr(signal, "SIGALRM"):
    signal.SIGALRM = signal.SIGTERM
if not hasattr(signal, "alarm"):
    def _no_alarm(seconds=0):
        # No-op on Windows – transformers expects signal.alarm but it's unavailable
        return None
    signal.alarm = _no_alarm
import sys
import torch
import numpy as np
import sounddevice as sd
from transformers import AutoProcessor, AutoModelForCTC

MODEL_NAME = "reazon-research/japanese-zipformer-base-k2-rs35kh-bpe"
processor = AutoProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForCTC.from_pretrained(MODEL_NAME)
model.eval()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(DEVICE)

SAMPLE_RATE = 16000
CHANNELS = 1

def record_audio(duration: float = 5.0) -> np.ndarray:
    print(f"Recording {duration}s…")
    audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="float32")
    sd.wait()
    return audio.squeeze()

def transcribe(audio: np.ndarray) -> str:
    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs.to(DEVICE)).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(predicted_ids)[0]

def run_record():
    wav = record_audio(duration=4.0)
    text = transcribe(wav)
    print(f"\n>>> Transcription: {text}\n")

def run_test_file():
    path = input("Enter path to a WAV file (16kHz mono): ").strip()
    try:
        import soundfile as sf
        audio, sr = sf.read(path)
        if sr != SAMPLE_RATE:
            print(f"Resampling from {sr}Hz to {SAMPLE_RATE}Hz…")
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        text = transcribe(audio)
        print(f"\n>>> Transcription: {text}\n")
    except Exception as e:
        print(f"Error loading file: {e}")

def main():
    while True:
        print("=== STT Demo TUI ===")
        print("1) Record from microphone")
        print("2) Transcribe a local WAV file")
        print("3) Exit")
        choice = input("Select an option: ").strip()
        if choice == "1":
            run_record()
        elif choice == "2":
            run_test_file()
        elif choice == "3":
            print("Goodbye!")
            sys.exit(0)
        else:
            print("Invalid choice, try again.")

if __name__ == "__main__":
    main()
