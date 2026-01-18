import sys
import os
import time
import queue
import threading
import numpy as np
import torch
import pyaudio
import signal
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
CHUNK_SIZE = 512
SILENCE_DURATION = 1.0 # Reduced slightly since we have padding now
PRE_SPEECH_BUFFER_DURATION = 1.0 # Seconds of audio to keep BEFORE speech starts
FORCED_CUT_DURATION = 20.0
MODEL_NAME = "reazon-research/japanese-zipformer-base-k2-rs35kh-bpe"
INPUT_DEVICE_INDEX = 1

from collections import deque

class ReazonRecorder:
    def __init__(self, device=None, input_index=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.input_index = input_index if input_index is not None else INPUT_DEVICE_INDEX
        self.is_running = False
        self.audio_queue = queue.Queue()
        self.frames = []
        self.is_speaking = False
        self.speech_start_time = 0
        self.silence_counter = 0
        
        # Ring Buffer for Pre-Speech
        chunks_per_sec = SAMPLE_RATE / CHUNK_SIZE
        self.pre_buffer_len = int(PRE_SPEECH_BUFFER_DURATION * chunks_per_sec)
        self.pre_speech_buffer = deque(maxlen=self.pre_buffer_len)
        
        # Result queues
        self.final_text_queue = queue.Queue()
        
        # Model
        print(f"[ReazonRecorder] Loading Model ({MODEL_NAME})...")
        self.processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
        self.model = AutoModelForCTC.from_pretrained(MODEL_NAME, trust_remote_code=True)
        self.model.eval()
        self.model.to(self.device)
        
        # VAD
        print("[ReazonRecorder] Loading VAD...")
        self.vad_model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        (self.get_speech_timestamps, _, _, _, _) = utils
        
        # Audio
        self.p = pyaudio.PyAudio()
        self.stream = None

    def start(self):
        print(f"[ReazonRecorder] Opening Audio Device Index: {self.input_index}")
        self.is_running = True
        self.stream = self.p.open(format=pyaudio.paInt16,
                                  channels=1,
                                  rate=SAMPLE_RATE,
                                  input=True,
                                  input_device_index=self.input_index,
                                  frames_per_buffer=CHUNK_SIZE)
        
        self.listen_thread = threading.Thread(target=self._listen_loop)
        self.listen_thread.start()

    def shutdown(self):
        self.is_running = False
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.p.terminate()

    def get_result(self, timeout=None):
        try:
            return self.final_text_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    # VAD State Callback
    def set_on_vad_change(self, callback):
        self.on_vad_change = callback

    def _listen_loop(self):
        while self.is_running:
            try:
                data = self.stream.read(CHUNK_SIZE, exception_on_overflow=False)
                audio_chunk = np.frombuffer(data, dtype=np.int16)
                audio_float32 = audio_chunk.astype(np.float32) / 32768.0
                
                # VAD Check
                speech_prob = self.vad_model(torch.from_numpy(audio_float32), SAMPLE_RATE).item()
                is_speech = speech_prob > 0.5 
                
                if hasattr(self, 'on_vad_change'):
                    self.on_vad_change(is_speech, speech_prob)

                current_time = time.time()

                if is_speech:
                    if not self.is_speaking:
                        # TRIGGER START
                        self.is_speaking = True
                        self.speech_start_time = current_time
                        self.frames = []
                        # Prepend the buffer!
                        self.frames.extend(self.pre_speech_buffer)
                        self.pre_speech_buffer.clear() # Optional, but good practice
                    
                    self.silence_counter = 0
                    self.frames.append(audio_chunk)
                    
                    if (current_time - self.speech_start_time) > FORCED_CUT_DURATION:
                        self._finalize_transcription(forced=True)
                        self.frames = [] 
                        self.speech_start_time = current_time
                else:
                    if self.is_speaking:
                        # TRIGGER CONTINUING (Hangover)
                        self.silence_counter += (CHUNK_SIZE / SAMPLE_RATE)
                        self.frames.append(audio_chunk)
                        
                        if self.silence_counter > SILENCE_DURATION:
                            self.is_speaking = False
                            self._finalize_transcription(forced=False)
                    else:
                        # SILENCE -> ADD TO RING BUFFER
                        self.pre_speech_buffer.append(audio_chunk)
                        
            except Exception as e:
                pass 

    def _transcribe_worker(self, audio_float32):
        try:
            # Reazon / HF Transformers inference
            inputs = self.processor(audio_float32, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            with torch.no_grad():
                logits = self.model(**inputs.to(self.device)).logits
            predicted_ids = torch.argmax(logits, dim=-1)
            text = self.processor.batch_decode(predicted_ids)[0]
            
            # Filter <unk> and filler tokens
            text = text.replace("<unk>", "").replace("▁", "").strip()
            
            if text:
                self.final_text_queue.put(text)
        except Exception as e:
            self.final_text_queue.put(f"[Error: {e}]")

    def _finalize_transcription(self, forced=False):
        if not self.frames:
            return

        full_audio = np.concatenate(self.frames).astype(np.float32) / 32768.0
        
        # Run in thread to not block listening
        t = threading.Thread(target=self._transcribe_worker, args=(full_audio,))
        t.start()

def make_layout():
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="vad_status", size=3),
        Layout(name="body"),
        Layout(name="footer", size=3)
    )
    return layout

def main():
    console = Console()
    layout = make_layout()
    
    layout["header"].update(Panel(Text("🥔 ReazonSpeech Live Demo with VAD", justify="center", style="bold green")))
    layout["vad_status"].update(Panel("VAD Status: [dim]Initializing...[/dim]", title="VAD Monitor"))
    layout["body"].update(Panel("", title="Live Transcription Log"))
    layout["footer"].update(Panel("Press Ctrl+C to exit", style="dim"))
    
    recorder = ReazonRecorder()
    
    # VAD Callback to update UI
    def update_vad_status(is_speech, prob):
        status_color = "green" if is_speech else "red"
        status_text = "SPEAKING" if is_speech else "SILENCE"
        layout["vad_status"].update(Panel(f"State: [{status_color}]{status_text}[/{status_color}]  Prob: {prob:.4f}", title="VAD Monitor"))

    recorder.set_on_vad_change(update_vad_status)
    recorder.start()
    
    history = []
    
    try:
        with Live(layout, refresh_per_second=10, screen=True) as live:
            while True:
                result = recorder.get_result(timeout=0.05)
                
                if result:
                    history.append(f"[yellow]{time.strftime('%H:%M:%S')}[/yellow] {result}")
                    if len(history) > 15:
                        history.pop(0)
                    log_content = "\n".join(history)
                    layout["body"].update(Panel(log_content, title="Live Transcription Log", border_style="blue"))
                    
    except KeyboardInterrupt:
        pass
    finally:
        recorder.shutdown()
        print("Goodbye!")

if __name__ == "__main__":
    main()
