class PotatoRecorder:
    def __init__(self, **kwargs):
        print("Mock PotatoRecorder Initialized")
    
    def start(self):
        print("Mock PotatoRecorder Started")
    
    def shutdown(self):
        print("Mock PotatoRecorder Shutdown")
    
    def text(self, timeout=None):
        return None
    
    @property
    def is_speaking(self):
        return False

    @staticmethod
    def get_audio_devices():
        return ["Mock Device"]
