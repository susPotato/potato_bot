import time
import threading
from potato_recorder import PotatoRecorder

class STTClient:
    def __init__(self, callback, log_callback=None, turn_delay=2.0, model="large-v3-turbo", language="ja", input_device_index=None):
        """
        Initialize the STT Client.
        
        Args:
            callback (function): Function to call with the full sentence text when a turn is complete.
            log_callback (function): Function to call with log messages (for UI).
            turn_delay (float): Seconds of silence to wait before considering a turn complete.
            model (str): Whisper model to use.
            model (str): Whisper model to use.
            language (str): Language code.
            input_device_index (int): Audio device index.
        """
        self.callback = callback
        self.log_callback = log_callback
        self.turn_delay = turn_delay
        self.running = False
        self.thread = None
        
        # Buffer state
        self.sentence_buffer = []
        self.last_text_time = 0
        
        # Initialize Recorder
        self._log("Initializing PotatoRecorder...")
        self.recorder = PotatoRecorder(
            model=model,
            language=language,
            silero_sensitivity=0.05,
            enable_realtime_transcription=False,
            on_realtime_transcription_update=None,
            input_device_index=input_device_index
        )
        self._log("PotatoRecorder Initialized.")

    def _log(self, message):
        """Helper to send logs to callback and print."""
        print(f"[STT_CLIENT] {message}")
        if self.log_callback:
            self.log_callback(message)

    @staticmethod
    def get_audio_devices():
        return PotatoRecorder.get_audio_devices()

    @property
    def is_speaking(self):
        return self.recorder.is_speaking

    def start(self):
        """Start the STT listening loop in a background thread."""
        if self.running:
            return
        
        self.running = True
        self.recorder.start()
        
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        self._log("STT Client Started.")

    def stop(self):
        """Stop the STT loop."""
        self.running = False
        self.recorder.shutdown()
        if self.thread:
            self.thread.join(timeout=2.0)
        self._log("STT Client Stopped.")

    def _loop(self):
        """Internal listening loop."""
        self._log("STT Listening Loop Active.")
        
        while self.running:
            try:
                # Poll for text (non-blockingish)
                text = self.recorder.text(timeout=0.1)
                
                if text:
                    self._log(f"Raw Input: {text}")
                    self.sentence_buffer.append(text)
                    self.last_text_time = time.time()
                
                # Check for Turn End
                if self.sentence_buffer:
                    time_since_last = time.time() - self.last_text_time
                    
                    if (time_since_last > self.turn_delay) and not self.recorder.is_speaking:
                        # Turn Complete!
                        full_text = " ".join(self.sentence_buffer)
                        self._log(f"Turn Finalized: {full_text}")
                        
                        # Trigger Callback
                        if self.callback:
                            try:
                                self.callback(full_text)
                            except Exception as e:
                                self._log(f"Error in STT callback: {e}")
                        
                        # Reset Buffer
                        self.sentence_buffer = []
            
            except Exception as e:
                self._log(f"Error in STT loop: {e}")
                time.sleep(1)

if __name__ == "__main__":
    # Simple test if run directly
    def test_cb(text):
        print(f">>> CALLBACK RECEIVED: {text}")

    client = STTClient(callback=test_cb)
    client.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        client.stop()
