import sys
import os
import time
import queue
import threading
import numpy as np
import torch
import pyaudio
import signal
from collections import deque
from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.live import Live
from rich.text import Text
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq, pipeline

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
SILENCE_DURATION = 1.0
PRE_SPEECH_BUFFER_DURATION = 1.0 # 1 second pre-buffer
FORCED_CUT_DURATION = 20.0
MODEL_NAME = "kotoba-tech/kotoba-whisper-v2.2"
INPUT_DEVICE_INDEX = 1

class KotobaRecorder:
    def __init__(self, device=None, input_index=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.input_index = input_index if input_index is not None else INPUT_DEVICE_INDEX
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        self.is_running = False
        self.audio_queue = queue.Queue()
        self.frames = []
        self.is_speaking = False
        self.speech_start_time = 0
        self.silence_counter = 0
        
        # Ring Buffer
        chunks_per_sec = SAMPLE_RATE / CHUNK_SIZE
        self.pre_buffer_len = int(PRE_SPEECH_BUFFER_DURATION * chunks_per_sec)
        self.pre_speech_buffer = deque(maxlen=self.pre_buffer_len)
        
        # Result Queue
        self.final_text_queue = queue.Queue()
        
        # Load Model
        print(f"[KotobaRecorder] Loading Model ({MODEL_NAME})...")
        self.processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            MODEL_NAME, 
            torch_dtype=self.torch_dtype, 
            low_cpu_mem_usage=True, 
            use_safetensors=True,
            trust_remote_code=True
        )
        self.model.to(self.device)
        self.model.eval()

        print("[KotobaRecorder] Loading VAD...")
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
        print(f"[KotobaRecorder] Opening Audio Device Index: {self.input_index}")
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

    def set_on_vad_change(self, callback):
        self.on_vad_change = callback

    def _listen_loop(self):
        while self.is_running:
            try:
                data = self.stream.read(CHUNK_SIZE, exception_on_overflow=False)
                audio_chunk = np.frombuffer(data, dtype=np.int16)
                audio_float32 = audio_chunk.astype(np.float32) / 32768.0
                
                # VAD
                speech_prob = self.vad_model(torch.from_numpy(audio_float32), SAMPLE_RATE).item()
                is_speech = speech_prob > 0.5 
                
                if hasattr(self, 'on_vad_change'):
                    self.on_vad_change(is_speech, speech_prob)

                current_time = time.time()

                if is_speech:
                    if not self.is_speaking:
                        self.is_speaking = True
                        self.speech_start_time = current_time
                        self.frames = []
                        # Include pre-buffer
                        self.frames.extend(self.pre_speech_buffer)
                        self.pre_speech_buffer.clear()
                    
                    self.silence_counter = 0
                    self.frames.append(audio_chunk)
                    
                    if (current_time - self.speech_start_time) > FORCED_CUT_DURATION:
                        self._finalize_transcription(forced=True)
                        self.frames = [] 
                        self.speech_start_time = current_time
                else:
                    if self.is_speaking:
                        self.silence_counter += (CHUNK_SIZE / SAMPLE_RATE)
                        self.frames.append(audio_chunk)
                        
                        if self.silence_counter > SILENCE_DURATION:
                            self.is_speaking = False
                            self._finalize_transcription(forced=False)
                    else:
                        self.pre_speech_buffer.append(audio_chunk)
                        
            except Exception:
                pass 

    def _transcribe_worker(self, audio_float32):
        try:
            # Tokenizer/Processor Features
            input_features = self.processor(audio_float32, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
            input_features = input_features.to(self.device, dtype=self.torch_dtype)

            # Generate
            with torch.no_grad():
                generated_ids = self.model.generate(
                    input_features, 
                    language="ja", 
                    task="transcribe",
                    max_new_tokens=128
                )
            
            # Decode
            text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            text = text.strip()
            
            if text:
                self.final_text_queue.put(text)
        except Exception as e:
            self.final_text_queue.put(f"[Error: {e}]")

    def _finalize_transcription(self, forced=False):
        if not self.frames:
            return

        full_audio = np.concatenate(self.frames).astype(np.float32) / 32768.0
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
    
    layout["header"].update(Panel(Text(f"🥔 Kotoba-Whisper Live Demo\nModel: {MODEL_NAME}", justify="center", style="bold magenta")))
    layout["vad_status"].update(Panel("VAD Status: [dim]Initializing...[/dim]", title="VAD Monitor"))
    layout["body"].update(Panel("", title="Live Transcription Log"))
    layout["footer"].update(Panel("Press Ctrl+C to exit", style="dim"))
    
    recorder = KotobaRecorder()
    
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
                    layout["body"].update(Panel("\n".join(history), title="Live Transcription Log", border_style="magenta"))
                    
    except KeyboardInterrupt:
        pass
    finally:
        recorder.shutdown()
        print("Goodbye!")

if __name__ == "__main__":
    main()
