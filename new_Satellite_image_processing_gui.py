#Project: Jacobs Ladder - GUI Version
#Make sure the current script's directory is in PATH for DLL loading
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

#Import libraries
from rtlsdr import RtlSdr
from scipy.signal import hilbert, butter, lfilter
from PIL import Image, ImageEnhance
import numpy as np
import ephem
from datetime import datetime
import cv2
import time
import scipy.signal
import wave

#Hard-coded TLE data for NOAA satellites
TLE_DATA = {
    "NOAA 15": (
        "NOAA 15",
        "1 25338U 98030A   24321.77414180  .00000344  00000-0  15958-3 0  9997",
        "2 25338  98.5562 345.6452 0009346 235.1237 124.9065 14.26797458379191"
    ),
    "NOAA 18": (
        "NOAA 18",
        "1 28654U 05018A   24321.77155770  .00000389  00000-0  23047-3 0  9999",
        "2 28654  98.8633  37.3953 0013939 354.7359   5.3665 14.13422230  4815"
    ),
    "NOAA 19": (
        "NOAA 19",
        "1 33591U 09005A   24321.74520476  .00000372  00000-0  22295-3 0  9997",
        "2 33591  99.0283  19.0265 0013248 218.9086 141.1133 14.13201259813171"
    )
}

#Satellite frequencies in Hz
SATELLITE_FREQUENCIES = {
    "NOAA 15": 137.62e6,
    "NOAA 18": 137.9125e6,
    "NOAA 19": 137.1e6
}

#Function to calculate the next satellite pass and frequency
def get_next_satellite_frequency(satellite_name=None, min_elevation_threshold=10):
    """
    Determines the next satellite pass and its frequency.
    
    Args:
        satellite_name (str): Optional name of specific satellite to track
        min_elevation_threshold (float): Minimum elevation in degrees
        
    Returns:
        tuple: (frequency, satellite_object) or (None, None) if no suitable pass
    """
    observer = ephem.Observer()
    observer.lat, observer.lon = '26.29680570754119', '-98.2150995148041'
    observer.date = ephem.now()

    # Create satellite objects
    satellites = []
    if satellite_name:
        if satellite_name in TLE_DATA:
            tle = TLE_DATA[satellite_name]
            sat = ephem.readtle(*tle)
            satellites.append((sat, SATELLITE_FREQUENCIES[satellite_name], satellite_name))
    else:
        for name, tle in TLE_DATA.items():
            sat = ephem.readtle(*tle)
            satellites.append((sat, SATELLITE_FREQUENCIES[name], name))

    next_satellite = None
    earliest_pass_time = None

    for sat, freq, name in satellites:
        try:
            next_pass = observer.next_pass(sat)
            max_elevation = np.degrees(float(next_pass[5]))
            
            if max_elevation > min_elevation_threshold:
                if earliest_pass_time is None or next_pass[0] < earliest_pass_time:
                    earliest_pass_time = next_pass[0]
                    next_satellite = (freq, sat)
                    print(f"Found next pass for {name} at elevation {max_elevation:.1f}°")
        except Exception as e:
            print(f"Error finding pass for {name}: {e}")

    return next_satellite if next_satellite else (None, None)

#Function to write samples to a WAV file
def write_wav_file(file_path, sample_rate, samples, target_sample_rate=44100):
    """
    Writes samples to a WAV file.
    
    Args:
        file_path: Path to save the WAV file.
        sample_rate: Original sample rate of the samples.
        samples: Captured samples.
        target_sample_rate: Target sample rate for the WAV file.
    """
    #Resample the samples to the target sample rate if needed
    if sample_rate != target_sample_rate:
        print(f"Resampling from {sample_rate/1e6:.3f} MHz to {target_sample_rate/1e6:.3f} MHz")
        samples = scipy.signal.resample(samples, int(len(samples) * target_sample_rate / sample_rate))
        sample_rate = target_sample_rate

    #Convert samples to int16 format for WAV file
    scaled_samples = np.int16(samples.real / np.max(np.abs(samples)) * 32767)
    
    #Ensure mono audio
    if scaled_samples.ndim > 1:
        scaled_samples = scaled_samples[:, 0]

    with wave.open(file_path, 'w') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(scaled_samples.tobytes())
    print(f"WAV file saved as '{file_path}'")

#Function to read samples from a WAV file
def read_wav_file(file_path):
    """
    Reads samples from a WAV file and normalizes them to float range.
    
    Args:
        file_path: Path to the WAV file.
        
    Returns:
        Tuple containing the samples and the sample rate.
    """
    with wave.open(file_path, 'r') as wav_file:
        sample_rate = wav_file.getframerate()
        num_samples = wav_file.getnframes()
        samples = np.frombuffer(wav_file.readframes(num_samples), dtype=np.int16)
        samples = samples / 32767.0
    print(f"Read WAV file '{file_path}' with {num_samples} samples at {sample_rate/1e6:.3f} MHz")
    return samples, sample_rate

#Function to calculate the Doppler shift
def calculate_doppler_shift(satellite, observer, base_frequency):
    observer.date = ephem.now()
    satellite.compute(observer)
    relative_velocity = satellite.range_velocity
    speed_of_light = 299792458
    doppler_shift = base_frequency * (relative_velocity / speed_of_light)
    print(f"Doppler shift: {doppler_shift/1e3:.1f} kHz")
    return doppler_shift

#Capture samples from SDR
def capture_samples(sample_rate=2.048e6, capture_duration=30, center_freq=None, 
                   save_as_wav=False, satellite=None, gain=0, plot_callback=None,
                   signal_quality_callback=None):
    """
    Captures samples from the SDR with Doppler shift correction.
    
    Args:
        sample_rate (float): SDR sample rate in Hz
        capture_duration (int): Duration to capture in seconds
        center_freq (float): Base center frequency in Hz
        save_as_wav (bool): Whether to save as WAV file
        satellite (ephem.Body): Satellite object for Doppler correction
        gain (int): SDR gain in dB
        plot_callback (callable): Optional callback for real-time plotting
        signal_quality_callback (callable): Optional callback for signal quality updates
        
    Returns:
        tuple: (samples, snr) or (None, None) if capture failed
    """
    if center_freq is None or satellite is None:
        print("No satellite or frequency provided")
        return None, None

    print(f"Starting capture at {center_freq/1e6:.3f} MHz for {capture_duration} seconds")
    try:
        sdr = RtlSdr()
        sdr.sample_rate = sample_rate
        sdr.center_freq = center_freq
        sdr.gain = gain  # Set the gain value provided

        observer = ephem.Observer()
        observer.lat, observer.lon = '26.29680570754119', '-98.2150995148041'
        observer.date = ephem.now()

        samples = []
        start_time = time.time()
        last_doppler_update = start_time
        last_quality_update = start_time

        while time.time() - start_time < capture_duration:
            current_time = time.time()
            
            # Update Doppler shift every 5 seconds
            if current_time - last_doppler_update >= 5:
                doppler_shift = calculate_doppler_shift(satellite, observer, center_freq)
                sdr.center_freq = center_freq + doppler_shift
                last_doppler_update = current_time
            
            new_samples = sdr.read_samples(1024 * 256)
            if len(new_samples) > 0:
                samples.extend(new_samples)
                
                # Update signal quality metrics every second
                if current_time - last_quality_update >= 1 and signal_quality_callback is not None:
                    # Calculate current SNR and signal strength
                    recent_samples = np.array(samples[-1024*256:])
                    signal_power = np.mean(np.abs(recent_samples) ** 2)
                    noise_power = np.mean(np.abs(recent_samples - np.mean(recent_samples)) ** 2)
                    current_snr = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else 0
                    signal_strength = np.mean(np.abs(recent_samples))
                    
                    # Get current Doppler shift
                    current_doppler = calculate_doppler_shift(satellite, observer, center_freq)
                    
                    signal_quality_callback(current_snr, signal_strength, current_doppler)
                    last_quality_update = current_time
                
                if plot_callback is not None:
                    normalized_samples = new_samples / np.max(np.abs(new_samples))
                    y_data_db = 20 * np.log10(np.abs(normalized_samples) + 1e-6)
                    x_data = np.linspace(0, len(samples) / sample_rate, len(y_data_db))
                    plot_callback(list(zip(x_data, y_data_db)))

        sdr.close()

        if not samples:
            print("No samples captured")
            return None, None

        samples = np.array(samples)
        signal_power = np.mean(np.abs(samples) ** 2)
        noise_power = np.mean(np.abs(samples - np.mean(samples)) ** 2)
        final_snr = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else float('inf')
        print(f"Capture complete. SNR: {final_snr:.1f} dB")

        if save_as_wav:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            wav_filename = f'satellite_capture_{timestamp}.wav'
            write_wav_file(wav_filename, sample_rate, samples)

        return samples, final_snr
        
    except Exception as e:
        print(f"Error during capture: {str(e)}")
        if 'sdr' in locals():
            sdr.close()
        return None, None

#Demodulate FM signal
def fm_demodulate(signal, chunk_size=1_000_000, plot_callback=None):
    """
    Demodulates an FM signal in chunks to handle large signals efficiently.
    
    Args:
        signal: The captured signal.
        chunk_size: Number of samples to process at a time.
        plot_callback: Optional callback for plotting demodulated signal.
        
    Returns:
        Demodulated signal.
    """
    print("Demodulating FM signal...")
    signal = np.real(signal)
    demodulated = []

    for start in range(0, len(signal), chunk_size):
        end = min(start + chunk_size, len(signal))
        
        analytic_signal = hilbert(signal[start:end])
        phase = np.unwrap(np.angle(analytic_signal))
        chunk_demodulated = np.diff(phase)

        demodulated.append(chunk_demodulated)
        
        if plot_callback is not None:
            x_data = np.arange(start, end)
            y_data = chunk_demodulated
            plot_callback(list(zip(x_data, y_data)))

    demodulated = np.concatenate(demodulated)
    demodulated = np.convolve(demodulated, np.ones(5) / 5, mode='same')
    print("FM demodulation complete")
    return demodulated

#Apply band-pass filter
def band_pass_filter(data, low_cutoff, high_cutoff, sample_rate):
    """
    Applies a band-pass filter to the signal.
    """
    print(f"Applying band-pass filter ({low_cutoff/1e3:.1f} kHz - {high_cutoff/1e3:.1f} kHz)")
    nyquist_rate = sample_rate / 2.0

    if not (0 < low_cutoff < nyquist_rate) or not (0 < high_cutoff < nyquist_rate):
        raise ValueError(f"Cutoff frequencies must be between 0 and {nyquist_rate}.")
    if low_cutoff >= high_cutoff:
        raise ValueError(f"Low cutoff frequency must be less than high cutoff frequency.")

    normalized_low = low_cutoff / nyquist_rate
    normalized_high = high_cutoff / nyquist_rate

    b, a = butter(5, [normalized_low, normalized_high], btype='band')
    filtered = lfilter(b, a, data)
    print("Band-pass filter applied")
    return filtered

#Decode APT signal
def decode_apt_signal(demodulated_signal, sample_rate=2.048e6, initial_line_length=2080,
                     initial_threshold=129, max_retries=5, timeout=10, plot_callback=None):
    """
    Decodes the APT signal to extract image data.
    """
    print("Decoding APT signal...")
    line_length = initial_line_length
    threshold = initial_threshold

    for attempt in range(max_retries):
        print(f"Attempt {attempt + 1}/{max_retries} (line length: {line_length}, threshold: {threshold})")
        start_time = time.time()
        rescaled_signal = np.interp(
            demodulated_signal,
            (demodulated_signal.min(), demodulated_signal.max()),
            (0, 255)
        ).astype(np.uint8)

        if plot_callback is not None:
            x_data = np.arange(len(rescaled_signal[:2000]))
            y_data = rescaled_signal[:2000]
            plot_callback(list(zip(x_data, y_data)))

        image_lines = []
        current_line = []
        sync_locations = []

        for i in range(len(rescaled_signal)):
            if time.time() - start_time > timeout:
                print("Decoding timeout reached")
                break

            if rescaled_signal[i] > threshold:
                sync_locations.append(i)
                if current_line and len(current_line) == line_length:
                    image_lines.append(current_line)
                current_line = []
            current_line.append(rescaled_signal[i])

        if image_lines:
            try:
                image_array = np.array(image_lines)
                print(f"Successfully decoded {len(image_lines)} lines")
                return image_array
            except ValueError:
                pass

        line_length = max(2060, min(2100, line_length + (-10 if attempt % 2 == 0 else 10)))
        threshold = max(100, min(200, threshold - 10))

    print("Failed to decode APT signal after all attempts")
    return None

#Create image from decoded lines
def create_image_from_lines(image_lines):
    """
    Creates and saves an image from the decoded APT lines.
    """
    print("Creating image from decoded lines...")
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    image_data = clahe.apply(image_lines)
    img = Image.fromarray(image_data).convert('L')
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.5)
    print("Image creation complete")
    return img
