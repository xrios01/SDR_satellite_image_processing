import os
import ctypes

# ========= Step 1: Load DLL =========
print("[INFO] Setting up environment...")
os.environ['PATH'] = os.path.dirname(os.path.abspath(__file__)) + os.pathsep + os.environ['PATH']

print("[INFO] Attempting to load librtlsdr.dll...")
try:
    dll_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "librtlsdr.dll")
    ctypes.CDLL(dll_path)
    print("[SUCCESS] librtlsdr.dll loaded successfully.")
except OSError as e:
    print("[ERROR] Failed to load librtlsdr.dll:", e)


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from rtlsdr import RtlSdr
from scipy.ndimage import median_filter

# ========= Step 2: Configure SDR =========
print("[INFO] Initializing SDR...")
sdr = RtlSdr()
sdr.sample_rate = 2.048e6  # 2.048 MHz
sdr.gain = 40              # Adjust as needed
print(f"[INFO] SDR configured: sample_rate = {sdr.sample_rate} Hz, gain = {sdr.gain} dB")

# ========= Step 3: Define Frequency Range =========
start_freq = 18e6  # 18 MHz
end_freq = 30e6    # 30 MHz
step_size = 50e3   # 50 kHz
frequencies = np.arange(start_freq, end_freq, step_size)
print(f"[INFO] Frequency range: {start_freq/1e6:.1f}–{end_freq/1e6:.1f} MHz in {step_size/1e3:.0f} kHz steps")
print(f"[INFO] Total frequencies to scan: {len(frequencies)}")

# ========= Step 4: Time Settings =========
scan_duration = 420  # Total time in seconds
interval = 5         # Interval between scans
print(f"[INFO] Scan will run for {scan_duration} seconds with {interval}-second intervals")

# ========= Step 5: Scan Loop =========
time_stamps = []
heatmap_data = []

print("\n[INFO] Starting radio observation...")
start_time = time.time()
iteration = 0

while (time.time() - start_time) < scan_duration:
    iteration += 1
    current_time = time.time() - start_time
    print(f"\n[SCAN {iteration}] Time Elapsed: {current_time:.2f} seconds")

    power_levels = []

    for i, freq in enumerate(frequencies):
        print(f"    [SCAN {iteration}] Reading {i+1}/{len(frequencies)}: {freq/1e6:.3f} MHz")
        sdr.center_freq = int(freq)

        try:
            samples = sdr.read_samples(256 * 1024)
        except Exception as e:
            print(f"    [WARNING] Failed to read samples at {freq/1e6:.3f} MHz: {e}")
            power = np.nan
        else:
            power = 10 * np.log10(np.mean(np.abs(samples)**2))
        
        power_levels.append(power)

    heatmap_data.append(power_levels)
    time_stamps.append(current_time)
    print(f"[SCAN {iteration}] Logged {len(power_levels)} frequencies at {current_time:.2f} sec")

    time.sleep(interval)

# ========= Step 6: Cleanup =========
print("[INFO] Closing SDR...")
sdr.close()

# ========= Step 7: Save & Filter =========
print("[INFO] Converting results to DataFrame...")
df = pd.DataFrame(heatmap_data, index=time_stamps, columns=frequencies)

print("[INFO] Saving CSV to 'radio_heatmap_data.csv'...")
df.to_csv("radio_heatmap_data.csv")

print("[INFO] Applying 2x2 median filter...")
df_filtered = median_filter(df.values, size=(2,2))

# ========= Step 8: Plot Heatmap =========
print("[INFO] Plotting heatmap...")
plt.figure(figsize=(10, 6))
plt.imshow(df_filtered.T, aspect="auto", cmap="inferno",
           extent=[df.index[0], df.index[-1], df.columns[0]/1e6, df.columns[-1]/1e6])
plt.colorbar(label="Signal Strength (dB)")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency (MHz)")
plt.title("Smoothed Radio Frequency Heatmap at Fixed Antenna Position")
plt.tight_layout()
plt.show()

print("[DONE] Observation complete.")
