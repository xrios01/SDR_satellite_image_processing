# Ensure the current script's directory is in PATH for DLL loading
import os
import ctypes


os.environ['PATH'] = os.path.dirname(os.path.abspath(__file__)) + os.pathsep + os.environ['PATH']

# Load the DLL explicitly to confirm it's being found
try:
    dll_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "librtlsdr.dll")
    ctypes.CDLL(dll_path)
    print("librtlsdr.dll loaded successfully.")
except OSError as e:
    print("Failed to load librtlsdr.dll:", e)




from rtlsdr import RtlSdr
import time
import numpy as np

sample_rate = 2.048e6
capture_duration = 30  # Desired capture duration

sdr = RtlSdr()
sdr.sample_rate = sample_rate
sdr.gain = 20
sdr.center_freq = 137.62e6  # Example frequency for NOAA-15

print("Starting sample capture...")
samples = []
start_time = time.time()

while (time.time() - start_time) < capture_duration:
    try:
        chunk_samples = sdr.read_samples(256 * 1024)
        samples.extend(chunk_samples)
    except Exception as e:
        print(f"Error during capture: {e}")
        break

sdr.close()
print(f"Capture completed. Total duration: {time.time() - start_time:.2f} seconds")
