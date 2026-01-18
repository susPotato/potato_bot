# stt_demo.py
"""
Demo script for real‑time speech‑to‑text using the Japanese Zipformer model
from HuggingFace (reazon-research/japanese-zipformer-base-k2-rs35kh-bpe).
It records audio from the default microphone, sends the waveform to the model,
and prints the transcription.
"""

import torch
import sounddevice as sd
import numpy as np
from transformers import AutoProcessor, AutoModelForCTC

# Model and processor
MODEL_NAME = "reazon-research/japanese-zipformer-base-k2-rs35kh-bpe"
processor = AutoProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForCTC.from_pretrained(MODEL_NAME)
model.eval()

# Use GPU if available
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(DEVICE)

# Audio settings (match model expectations)
SAMPLE_RATE = 16000  # Hz
CHANNELS = 1

def record_audio(duration: float = 5.0) -> np.ndarray:
    """Record `duration` seconds of mono audio and return a numpy array."""
    print(f"Recording {duration}s…")
    audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="float32")
    sd.wait()
    return audio.squeeze()

def transcribe(audio: np.ndarray) -> str:
    """Run the model on a waveform and return the decoded text."""
    # The processor expects a list of arrays
    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs.to(DEVICE)).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(predicted_ids)[0]
    return transcription

def main():
    try:
        while True:
            # Record a short utterance (adjust length as needed)
            wav = record_audio(duration=4.0)
            text = transcribe(wav)
            print(f"\n>>> Transcription: {text}\n")
            # Ask user whether to continue
            cont = input("Record another phrase? (y/n): ").strip().lower()
            if cont != "y":
                break
    except KeyboardInterrupt:
        print("\nDemo interrupted by user.")

if __name__ == "__main__":
    main()
