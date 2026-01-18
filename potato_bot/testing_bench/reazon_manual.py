import sys
import os
import time
import queue
import threading
import numpy as np
import torch
import pyaudio
import signal
import msvcrt  # For Windows keypress detection
from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.live import Live
from rich.text import Text
from transformers import AutoProcessor, AutoModelForCTC

# Windows Signal Fix
if not hasattr(signal, "SIGALRM"):
    signal.SIGALRM = signal.SIGTERM
if not hasattr(signal, "alarm"):
    def _no_alarm(seconds=0):
        return None
    signal.alarm = _no_alarm

# --- CONFIGURATION ---
SAMPLE_RATE = 16000
CHUNK_SIZE = 1024
MODEL_NAME = "reazon-research/japanese-zipformer-base-k2-rs35kh-bpe"
INPUT_DEVICE_INDEX = 1

class ReazonManualRecorder:
    def __init__(self, device=None, input_index=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.input_index = input_index if input_index is not None else INPUT_DEVICE_INDEX
        self.is_running = True # Main loop running
        self.is_recording = False # Audio capture state
        
        self.audio_frames = []
        self.final_text_queue = queue.Queue()
        
        # Model
        print(f"[ReazonManual] Loading Model ({MODEL_NAME})...")
        self.processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
        self.model = AutoModelForCTC.from_pretrained(MODEL_NAME, trust_remote_code=True)
        self.model.eval()
        self.model.to(self.device)
        
        # Audio
        print(f"[ReazonManual] Opening Audio Device Index: {self.input_index}")
        self.p = pyaudio.PyAudio()
        self.stream = self.p.open(format=pyaudio.paInt16,
                                  channels=1,
                                  rate=SAMPLE_RATE,
                                  input=True,
                                  input_device_index=self.input_index,
                                  frames_per_buffer=CHUNK_SIZE)
        
        # Start background listener
        self.listen_thread = threading.Thread(target=self._listen_loop)
        self.listen_thread.start()

    def toggle_recording(self):
        if self.is_recording:
            # STOP -> Transcribe
            self.is_recording = False
            self._finalize_transcription()
            return False # Now stopped
        else:
            # START -> Clear buffer
            self.audio_frames = []
            self.is_recording = True
            return True # Now recording

    def shutdown(self):
        self.is_running = False
        self.is_recording = False
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.p.terminate()

    def get_result(self, timeout=None):
        try:
            return self.final_text_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _listen_loop(self):
        while self.is_running:
            try:
                data = self.stream.read(CHUNK_SIZE, exception_on_overflow=False)
                if self.is_recording:
                    audio_chunk = np.frombuffer(data, dtype=np.int16)
                    self.audio_frames.append(audio_chunk)
            except Exception:
                pass 

    def _transcribe_worker(self, audio_float32):
        try:
            inputs = self.processor(audio_float32, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            with torch.no_grad():
                logits = self.model(**inputs.to(self.device)).logits
            predicted_ids = torch.argmax(logits, dim=-1)
            text = self.processor.batch_decode(predicted_ids)[0]
            
            # Filter artifacts
            text = text.replace("<unk>", "").replace("▁", "").strip()
            
            self.final_text_queue.put(text if text else "[No speech detected]")
        except Exception as e:
            self.final_text_queue.put(f"[Error: {e}]")

    def _finalize_transcription(self):
        if not self.audio_frames:
            self.final_text_queue.put("[No audio captured]")
            return

        full_audio = np.concatenate(self.audio_frames).astype(np.float32) / 32768.0
        
        # Run in thread
        t = threading.Thread(target=self._transcribe_worker, args=(full_audio,))
        t.start()

def make_layout():
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="status", size=3),
        Layout(name="body"),
        Layout(name="footer", size=3)
    )
    return layout

def main():
    recorder = ReazonManualRecorder()
    
    layout = make_layout()
    layout["header"].update(Panel(Text("Reazon Manual Recorder", justify="center", style="bold green")))
    layout["status"].update(Panel("Press '1' to START recording", style="dim", title="Status"))
    layout["body"].update(Panel("", title="Transcription Log"))
    layout["footer"].update(Panel("Press 'Ctrl+C' to Exit", style="dim"))
    
    history = []

    try:
        with Live(layout, refresh_per_second=10, screen=True) as live:
            while True:
                # 1. Check Keypress using msvcrt (Windows only, non-blocking)
                if msvcrt.kbhit():
                    key = msvcrt.getch()
                    if key == b'1':
                        is_rec = recorder.toggle_recording()
                        if is_rec:
                            layout["status"].update(Panel("● RECORDING... (Press '1' to Stop)", style="bold red", title="Status"))
                        else:
                            layout["status"].update(Panel("Processing...", style="yellow", title="Status"))
                
                # 2. Check Results
                result = recorder.get_result(timeout=0.05)
                if result:
                    history.append(f"[yellow]{time.strftime('%H:%M:%S')}[/yellow] {result}")
                    if len(history) > 15:
                        history.pop(0)
                    layout["body"].update(Panel("\n".join(history), title="Transcription Log", border_style="blue"))
                    
                    if not recorder.is_recording:
                         layout["status"].update(Panel("Ready. (Press '1' to Start)", style="green", title="Status"))

    except KeyboardInterrupt:
        pass
    finally:
        recorder.shutdown()
        print("Goodbye!")

if __name__ == "__main__":
    main()
