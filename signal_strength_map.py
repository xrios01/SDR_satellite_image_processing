import os
import ctypes


os.environ['PATH'] = os.path.dirname(os.path.abspath(__file__)) + os.pathsep + os.environ['PATH']

#Load the DLL explicitly to confirm it's being found
try:
    dll_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "librtlsdr.dll")
    ctypes.CDLL(dll_path)
    print("librtlsdr.dll loaded successfully.")
except OSError as e:
    print("Failed to load librtlsdr.dll:", e)


import numpy as np
import matplotlib.pyplot as plt
from rtlsdr import RtlSdr
import time

# Frequency scan settings
start_freq = 18e6  # 18 MHz
end_freq = 30e6    # 30 MHz
step_size = 100e3  # sdjust step size (maybe lower) for better capture
frequencies = np.arange(start_freq, end_freq, step_size)

# SDR settings
sdr = RtlSdr()
sdr.sample_rate = 2.048e6  # 2.048 MS/s
sdr.gain = 40

# User-defined duration per frequency (in seconds)
capture_duration = 5.0  # <- adjust this value (seconds of capture for each freq) 

# Compute how many samples to read per frequency
samples_per_freq = int(capture_duration * sdr.sample_rate)

powers = []
print(f"Capturing {capture_duration}s per frequency...")

for freq in frequencies:
    sdr.center_freq = int(freq)

    samples = sdr.read_samples(samples_per_freq)
    power = 10 * np.log10(np.mean(np.abs(samples)**2))
    powers.append(power)

    print(f"Freq {freq/1e6:.1f} MHz -> {power:.2f} dB")

sdr.close()

# Make heatmap-style display (1D vertical bar)
image_data = np.array(powers).reshape(-1, 1)

plt.figure(figsize=(2, 8))
plt.imshow(image_data, aspect='auto', cmap='plasma',
           extent=[0, 1, frequencies[0]/1e6, frequencies[-1]/1e6])
plt.colorbar(label='Signal Strength (dB)')
plt.xlabel("Sky Position")
plt.ylabel("Frequency (MHz)")
plt.title(f"Spectrum Snapshot ({capture_duration:.1f}s/freq)")
plt.xticks([])
plt.tight_layout()
plt.show()
