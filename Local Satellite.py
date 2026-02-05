import os
import ctypes


# Ensure the DLL is loaded for SDR functionality
os.environ['PATH'] = os.path.dirname(os.path.abspath(__file__)) + os.pathsep + os.environ['PATH']
try:
    dll_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "librtlsdr.dll")
    ctypes.CDLL(dll_path)
    print("librtlsdr.dll loaded successfully.")
except OSError as e:
    print("Failed to load librtlsdr.dll:", e)


import wave
import numpy as np
import pickle
from rtlsdr import RtlSdr
from datetime import datetime
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance
import ephem
import time
import requests
import cv2
import socket
import scipy.signal

"""
Function to fetch TLE data for a specific satellite from CelesTrak.

Args:
    satellite_name (str): The name of the satellite for which TLE data is fetched.

Returns:
    tuple: A tuple containing the three TLE lines if found, otherwise None.
"""
def fetch_tle_data(satellite_name):
    url = 'https://celestrak.com/NORAD/elements/weather.txt'  #URL for weather satellites
    response = requests.get(url)
    if response.status_code == 200:
        lines = response.text.splitlines()
        for i in range(len(lines)):
            if satellite_name in lines[i]:
                return lines[i], lines[i + 1], lines[i + 2]
    else:
        print("Failed to fetch TLE data.")
        return None

"""
Function to set up satellite objects using TLE data.

Returns:
    tuple: Satellite objects for NOAA 15, NOAA 18, and NOAA 19.
"""
def setup_satellites():
    use_request = input("Do you want to request TLE data from the internet? (yes/no): ").strip().lower() == 'yes'
    
    if use_request:
        # Fetch live TLE data from CelesTrak
        tle_noaa15 = fetch_tle_data("NOAA 15")
        tle_noaa18 = fetch_tle_data("NOAA 18")
        tle_noaa19 = fetch_tle_data("NOAA 19")
        if not (tle_noaa15 and tle_noaa18 and tle_noaa19):
            print("Error fetching TLE data. Exiting script.")
            exit()
    else:
        #Use hard-coded TLE data if live data is not requested
        tle_noaa15 = (
            "NOAA 15",
            "1 25338U 98030A   24321.77414180  .00000344  00000-0  15958-3 0  9997",
            "2 25338  98.5562 345.6452 0009346 235.1237 124.9065 14.26797458379191"
        )
        tle_noaa18 = (
            "NOAA 18",
            "1 28654U 05018A   24321.77155770  .00000389  00000-0  23047-3 0  9999",
            "2 28654  98.8633  37.3953 0013939 354.7359   5.3665 14.13422230  4815"
        )
        tle_noaa19 = (
            "NOAA 19",
            "1 33591U 09005A   24321.74520476  .00000372  00000-0  22295-3 0  9997",
            "2 33591  99.0283  19.0265 0013248 218.9086 141.1133 14.13201259813171"
        )
        print("Using hard-coded TLE data.")

    # Create satellite objects from TLE data
    noaa15 = ephem.readtle(*tle_noaa15)
    noaa18 = ephem.readtle(*tle_noaa18)
    noaa19 = ephem.readtle(*tle_noaa19)
    
    return noaa15, noaa18, noaa19

"""
Function to determine the next satellite pass and its frequency.

Args:
    noaa15, noaa18, noaa19: Satellite objects created using TLE data.
    min_elevation_threshold (float): Minimum elevation in degrees to consider a pass valid.

Returns:
    float: The frequency of the next satellite pass that meets the elevation criteria, or None.
"""
def get_next_satellite_frequency(noaa15, noaa18, noaa19, min_elevation_threshold = 10):
    observer = ephem.Observer()
    observer.lat, observer.lon = '26.29680570754119', '-98.2150995148041'  # Replace with coordinates
    observer.date = ephem.now()

    satellites = [
        (noaa15, 137.62e6, "NOAA-15"),
        (noaa18, 137.9125e6, "NOAA-18"),
        (noaa19, 137.1e6, "NOAA-19")
    ]

    next_satellite = None
    earliest_pass_time = None

    for sat, freq, name in satellites:
        try:
            next_pass = observer.next_pass(sat)
            max_elevation = next_pass[5]
            print(f"Full next_pass data for {name}: {next_pass}")
            print(f"Type of max_elevation: {type(max_elevation)}, Value: {max_elevation}")

            if isinstance(max_elevation, (float, int)):
                max_elevation_deg = np.degrees(max_elevation)
                if max_elevation_deg > min_elevation_threshold:
                    print(f"Max elevation (degrees): {max_elevation_deg:.2f}")
                    if earliest_pass_time is None or next_pass[0] < earliest_pass_time:
                        earliest_pass_time = next_pass[0]
                        next_satellite = (sat, freq, name)
        except Exception as e:
            print(f"Error finding pass for {name}: {e}")

    if next_satellite:
        print(f"Tuning to {next_satellite[2]} frequency ({next_satellite[1] / 1e6} MHz)")
        return next_satellite[1]
    else:
        print("No satellite pass found with sufficient elevation.")
        return None







"""
Function to write samples to a WAV file.

Args:
    file_path: Path to save the WAV file.
    sample_rate: Sample rate of the samples.
    samples: Captured or processed samples.
"""
def write_wav_file(file_path, sample_rate, samples, target_sample_rate = 44100):
    """
    Writes samples to a WAV file.

    Args:
        file_path (str): Path to save the WAV file.
        sample_rate (int): Original sample rate of the samples.
        samples (numpy.ndarray): Captured samples.
        target_sample_rate (int): Target sample rate for the WAV file.
    """
    #Check if samples array is empty or contains invalid data
    if len(samples) == 0 or np.max(np.abs(samples)) == 0:
        print("Error: No valid samples to write.")
        return

    #Resample the samples to the target sample rate if needed
    if sample_rate != target_sample_rate:
        samples = scipy.signal.resample(samples, int(len(samples) * target_sample_rate / sample_rate))
        sample_rate = target_sample_rate

    #Convert samples to int16 format for WAV file
    max_abs_value = np.max(np.abs(samples))
    if max_abs_value > 0:
        scaled_samples = np.int16(samples.real / max_abs_value * 32767)
    else:
        print("Error: Maximum value of samples is zero.")
        return

    #Ensure mono audio
    if scaled_samples.ndim > 1:
        scaled_samples = scaled_samples[:, 0]  #Use only the first channel

    #Write the WAV file
    try:
        with wave.open(file_path, 'w') as wav_file:
            wav_file.setnchannels(1)  #Mono channel
            wav_file.setsampwidth(2)  #2 bytes for int16
            wav_file.setframerate(int(sample_rate))  #Sample rate (44.100 MHz)
            wav_file.writeframes(scaled_samples.tobytes())
        print(f"WAV file saved as '{file_path}'.")
    except wave.Error as e:
        print(f"Error saving WAV file: {e}")








"""
Function to capture samples from SDR and stream data to the VM.

Args:
    host (str): The IP address of the VM.
    port (int): The port for data streaming.
    sample_rate (float): The SDR sample rate in Hz.
    capture_duration (int): Duration for capturing samples in seconds.
"""
def capture_and_stream(host, port, sample_rate = 2.048e6, capture_duration = 30, save_wav = True):
    """
    Captures samples from the SDR and streams data to the VM for processing.

    Args:
        host (str): The IP address of the VM.
        port (int): The port number for data streaming.
        sample_rate (float): The sample rate for the SDR in Hz.
        capture_duration (int): Duration for capturing samples in seconds.
        save_wav (bool): Flag to indicate if the captured data should be saved as a WAV file.
    """
    noaa15, noaa18, noaa19 = setup_satellites()
    center_freq = get_next_satellite_frequency(noaa15, noaa18, noaa19)
    if center_freq is None:
        print("No suitable satellite pass found. Exiting.")
        return

    sdr = RtlSdr()
    sdr.sample_rate = sample_rate
    sdr.center_freq = center_freq
    sdr.gain = 31

    observer = ephem.Observer()
    observer.lat, observer.lon = '26.29680570754119', '-98.2150995148041'
    observer.date = ephem.now()

    doppler_interval = 5
    last_doppler_update = 0

    captured_samples = []

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.connect((host, port))
            print("Connected to the VM. Streaming data...")
        except (socket.error, TimeoutError) as e:
            print(f"Failed to connect to VM: {e}")
            return

        start_time = time.time()
        valid_data_found = False

        while (time.time() - start_time) < capture_duration:
            current_time = time.time()
            elapsed_time = current_time - start_time
            print(f"Elapsed time: {elapsed_time:.2f} seconds")

            # Apply Doppler correction at the specified interval
            if (current_time - last_doppler_update) >= doppler_interval:
                doppler_shift = calculate_doppler_shift(noaa15, observer, center_freq)
                sdr.center_freq = center_freq + doppler_shift
                last_doppler_update = current_time
                print(f"Adjusted frequency: {sdr.center_freq:.2f} Hz")

            try:
                samples_chunk = sdr.read_samples(256 * 1024)
                if len(samples_chunk) == 0:
                    print("No samples captured. Exiting capture loop.")
                    break

                captured_samples.extend(samples_chunk)
                samples_chunk_real = np.real(samples_chunk).astype(np.float32)
                sock.sendall(pickle.dumps(samples_chunk_real))
                valid_data_found = True

            except Exception as e:
                print(f"Error capturing samples: {e}")
                break

            # Ensure loop runs for the full duration
            if elapsed_time >= capture_duration:
                print(f"Reached the capture duration of {capture_duration} seconds.")
                break

        if not valid_data_found:
            print("No valid data captured during the session. Exiting.")
        else:
            print("Capture complete. Data streaming stopped.")

        if save_wav and valid_data_found:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            wav_filename = f'satellite_capture_{timestamp}.wav'
            write_wav_file(wav_filename, sample_rate, np.array(captured_samples))

    sdr.close()








"""
Function to calculate Doppler shift for a satellite pass.

Args:
    satellite (ephem.Body): The satellite object.
    observer (ephem.Observer): The observer object with location and time.
    base_frequency (float): The base frequency of the satellite signal in Hz.

Returns:
    float: The Doppler shift in Hz.
"""
def calculate_doppler_shift(satellite, observer, base_frequency):
    satellite.compute(observer)
    relative_velocity = satellite.range_velocity
    speed_of_light = 299792458
    doppler_shift = base_frequency * (relative_velocity / speed_of_light)
    return doppler_shift








"""
Function to receive processed data from the VM and create an image.

Args:
    port (int): The port for receiving data.
"""
def receive_and_create_image(port = 12346, save_processed_wav = True):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(10)
        sock.bind(('', port))
        sock.listen(1)
        print("Waiting for the VM to send processed data...")
        conn, addr = sock.accept()
        print("Connected to VM for receiving processed data:", addr)

        data = b""
        try:
            while True:
                chunk = conn.recv(1024 * 1024)
                if not chunk:
                    print("End of data stream detected.")
                    break
                data += chunk
        except socket.timeout:
            print("Socket timed out. No data received for a while. Exiting.")
            conn.close()
            return

        conn.close()

        if not data:
            print("No data received. Exiting.")
            return

        processed_signal = pickle.loads(data)
        if processed_signal is None:
            print("No valid processed data received. Exiting.")
            return

        if save_processed_wav:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            processed_wav_filename = f'processed_satellite_{timestamp}.wav'
            write_wav_file(processed_wav_filename, 2.048e6, processed_signal)

        print("Received processed data from VM.")
        create_image_from_lines(processed_signal)

    print("Image creation process completed.")







"""
Function to create an image from processed APT data.

Args:
    image_lines (ndarray): A 2D array representing the image.
"""
def create_image_from_lines(image_lines):
    print("Creating image from processed APT lines...")
    clahe = cv2.createCLAHE(clipLimit = 2.0, tileGridSize = (8, 8))
    image_data = clahe.apply(image_lines)
    img = Image.fromarray(image_data).convert('L')

    plt.figure(figsize = (10, 6))
    plt.imshow(img, cmap='gray')
    plt.title("Preview of Decoded APT Image")
    plt.axis('off')
    plt.show()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'satellite_image_{timestamp}.png'
    img.save(filename)
    print(f"Image saved as '{filename}'.")

if __name__ == "__main__":
    #Step 1: Capture and stream to the VM
    capture_and_stream(host = 'localhost', port = 12345)
    
    #Step 2: Receive processed data and create an image
    receive_and_create_image(port = 12346)
