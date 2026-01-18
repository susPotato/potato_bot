import pyaudio
import sounddevice as sd

print(f"PyAudio Version: {pyaudio.__version__}")
print(f"SoundDevice Version: {sd.__version__}")

print("\n--- SoundDevice (sd.query_devices) ---")
print(sd.query_devices())

print("\n--- PyAudio (pa.get_device_info_by_index) ---")
p = pyaudio.PyAudio()
info = p.get_host_api_info_by_index(0)
numdevices = info.get('deviceCount')

for i in range(0, numdevices):
    if (p.get_device_info_by_host_api_device_index(0, i).get('maxInputChannels')) > 0:
        print(f"Input Device id {i} - {p.get_device_info_by_host_api_device_index(0, i).get('name')}")
