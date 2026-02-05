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
import pandas as pd
import matplotlib.pyplot as plt
import time
from rtlsdr import RtlSdr

# Configure SDR
sdr = RtlSdr()
sdr.sample_rate = 2.048e6  # 2.048 MHz sampling rate
sdr.gain = 40  # Adjust gain as needed

# Define frequency range
start_freq = 18e6  # 18 MHz
end_freq = 30e6  # 30 MHz
step_size = 100e3  # 100 kHz steps
frequencies = np.arange(start_freq, end_freq, step_size)

# Data collection parameters
scan_duration = 60  # Seconds
interval = 5  # Time between scans (seconds)

# Store data
time_stamps = []
heatmap_data = []

# Start scanning
print("Starting radio observation...")
start_time = time.time()
while (time.time() - start_time) < scan_duration:
    power_levels = []
    for freq in frequencies:
        sdr.center_freq = int(freq)
        samples = sdr.read_samples(256*1024)  # Capture samples
        power = 10 * np.log10(np.mean(np.abs(samples)**2))  # Convert to dB
        power_levels.append(power)

    # Save data
    heatmap_data.append(power_levels)
    time_stamps.append(time.time() - start_time)
    print(f"Logged data at {time_stamps[-1]:.2f} sec")
    time.sleep(interval)

sdr.close()

# Convert to DataFrame
df = pd.DataFrame(heatmap_data, columns=frequencies, index=time_stamps)

# Save to CSV (optional)
df.to_csv("radio_data.csv")

# Display the collected data
#import ace_tools as tools
#tools.display_dataframe_to_user(name="Radio Signal Data", dataframe=df)

plt.figure(figsize=(10, 6))
plt.imshow(df.T, aspect="auto", cmap="inferno", extent=[df.index[0], df.index[-1], df.columns[0]/1e6, df.columns[-1]/1e6])
plt.colorbar(label="Signal Strength (dB)")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency (MHz)")
plt.title("Radio Intensity Heatmap")
plt.show()

