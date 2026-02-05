#Project: Jacobs Ladder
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
import matplotlib.pyplot as plt
import cv2
import requests
import time
import scipy.signal
import wave
from matplotlib.animation import FuncAnimation







#Function to fetch TLE data for a specific satellite from CelesTrak
def fetch_tle_data(satellite_name):
    """Fetches TLE data for a specific satellite from CelesTrak."""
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







#Project name
print()
print("\033[91m=== Project: Jacobs Ladder ===\033[0m")
print()

#Ask the user if they want to request TLE data or use hard-coded data
use_request = input("Do you want to request TLE data from the internet? (yes/no): ").strip().lower() == 'yes'

#Fetch the latest TLE data or use hard-coded data
if use_request:
    # Fetch live data
    tle_noaa15 = fetch_tle_data("NOAA 15")
    tle_noaa18 = fetch_tle_data("NOAA 18")
    tle_noaa19 = fetch_tle_data("NOAA 19")

    #Check if fetching was successful
    if not (tle_noaa15 and tle_noaa18 and tle_noaa19):
        print("Error fetching TLE data. Exiting script.")
        exit()
else:
    #Hard-coded TLE data (update with current data as needed)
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

#Create satellite objects using the TLEs
noaa15 = ephem.readtle(*tle_noaa15)
noaa18 = ephem.readtle(*tle_noaa18)
noaa19 = ephem.readtle(*tle_noaa19)







#Function to calculate the next satellite pass and frequency
def get_next_satellite_frequency(min_elevation_threshold = 10):
    """
    Determines the next satellite pass and its frequency.

    Args:
        min_elevation_threshold (float): The minimum elevation in degrees for a satellite pass to be considered.

    Returns:
        float: The frequency of the next satellite pass, or None if no suitable pass is found.
    """
    #Observer Initialization: Sets the observer's location and current time
    observer = ephem.Observer()
    observer.lat, observer.lon = '26.29680570754119', '-98.2150995148041'  #Replace with current coordinates
    observer.date = ephem.now()  #Ensure the observer is set to the current date/time

    #Satellite List: Contains satellite objects and their respective frequencies in MHz
    satellites = [
        (noaa15, 137.62e6, "NOAA-15"),
        (noaa18, 137.9125e6, "NOAA-18"),
        (noaa19, 137.1e6, "NOAA-19")
    ]

    next_satellite = None  #Variable to hold the next satellite to be tuned
    earliest_pass_time = None  #Variable to track the earliest pass time

    #Pass Prediction Loop: Iterate over the list of satellites to find the next suitable pass
    for sat, freq, name in satellites:
        try:
            #Predict the next pass for the current satellite
            next_pass = observer.next_pass(sat)
            print(f"Full next_pass data for {name}: {next_pass}")  # Debugging line for detailed pass data

            #Extract the maximum elevation from the pass data (radians)
            max_elevation = next_pass[5]

            #Debug Information: Print the type and value of max_elevation before conversion
            print(f"Type of max_elevation: {type(max_elevation)}, Value: {max_elevation}")

            #Convert the elevation from radians to degrees for easier interpretation
            max_elevation_deg = np.degrees(float(max_elevation))

            #Debug Information: Print max elevation details
            print(f"Max elevation (radians): {max_elevation}")
            print(f"Max elevation (degrees): {max_elevation_deg:.2f}")

            #Check if the maximum elevation meets the specified threshold
            if max_elevation_deg > min_elevation_threshold:
                print(f"Next pass for {name}: {next_pass} with max elevation: {max_elevation_deg:.2f} degrees")

                #Selection Logic: Choose the satellite pass with the earliest time that meets the elevation condition
                if earliest_pass_time is None or next_pass[0] < earliest_pass_time:
                    earliest_pass_time = next_pass[0]
                    next_satellite = (freq, sat, name)
        except Exception as e:
            #Error Handling: Print errors encountered during pass prediction
            print(f"Error finding pass for {name}: {e}")

    #Return the frequency of the next satellite if found, or notify if no suitable pass was found
    if next_satellite:
        print(f"Tuning to {next_satellite[2]} frequency ({next_satellite[0] / 1e6} MHz)")
        return next_satellite[0], next_satellite[1]  #Return the frequency and satellite object
    else:
        print("No satellite pass found with sufficient elevation. Stopping the script.")
        return None, None  #Return None if no satellite meets the conditions







#Function to write samples to a WAV file with a common format of 44.1 KHz
def write_wav_file(file_path, sample_rate, samples, target_sample_rate = 44100):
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
        samples = scipy.signal.resample(samples, int(len(samples) * target_sample_rate / sample_rate))
        sample_rate = target_sample_rate

    #Convert samples to int16 format for WAV file
    scaled_samples = np.int16(samples.real / np.max(np.abs(samples)) * 32767)
    
    #Ensure mono audio
    if scaled_samples.ndim > 1:
        scaled_samples = scaled_samples[:, 0]  #Take only the first channel if there are multiple

    with wave.open(file_path, 'w') as wav_file:
        wav_file.setnchannels(1)  #Mono audio
        wav_file.setsampwidth(2)  #2 bytes for int16
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(scaled_samples.tobytes())
    print(f"WAV file saved as '{file_path}'.")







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
        samples = samples / 32767.0  #Normalize back to float range
    print(f"WAV file '{file_path}' read successfully.")
    return samples, sample_rate







#Function to calculate the Doppler shift for a given satellite and observer
def calculate_doppler_shift(satellite, observer, base_frequency):
    """
    Calculates the Doppler shift for a satellite signal relative to an observer.

    Args:
        satellite (ephem.Body): The satellite object for which Doppler shift is being calculated.
        observer (ephem.Observer): The observer object representing the location and time of the observation.
        base_frequency (float): The base frequency of the satellite signal in Hz.

    Returns:
        float: The Doppler shift in Hz.
    """

    """
    Doppler shift equation:
    
        f_doppler = [vs/(c-vs)]*fsource
        
        vs = velocity of source=7Km/sec approx

        c = speed in medium = 3*10^8m/sec

        fdoppler = [7*10^3m/sec/(3*10^8m/sec-7*10^3m/sec)]137*10^6 = 3.2KHz
    """
    observer.date = ephem.now()
    satellite.compute(observer)
    relative_velocity = satellite.range_velocity  #Range velocity in m/s
    speed_of_light = 299792458  #m/s
    doppler_shift = base_frequency * (relative_velocity / speed_of_light) #dont add 1
    return doppler_shift







#Capture samples from SDR and optionally save as a WAV file
def capture_samples(sample_rate = 2.048e6, capture_duration = 30, center_freq = None, save_as_wav = False, satellite = None): 
    """
    Captures samples from the SDR for a specified duration with Doppler shift correction for a given satellite,
    and visualizes the signal power in real-time (dB scale).

    Args:
        sample_rate (float): The sample rate of the SDR in Hz.
        capture_duration (int): The duration (in seconds) to capture samples.
        center_freq (float): The base center frequency for the SDR in Hz.
        save_as_wav (bool): Whether to save the captured samples as a WAV file.
        satellite (ephem.Body): The satellite object for which Doppler shift correction is applied.

    Returns:
        numpy.ndarray: The captured samples as a NumPy array.
        float: Signal to noise ratio (SNR) of the captured samples.
    """


    # Positive Elevation (0 to 90 degrees): The satellite is above the horizon and may be visible, with higher angles indicating it is more directly overhead.
    # Negative Elevation (<0 degrees): The satellite is below the horizon and cannot be seen or received by your antenna.
    # You should wait for a satellite pass with a positive elevation angle, preferably above 10-20 degrees, to have a chance of receiving and decoding the APT signal.



    #Note the positive Doppler shift when approaching from the North and negative Doppler shift when leaving to the South.


    if center_freq is None or satellite is None:
        print("No satellite frequency or satellite object available. Skipping sample capture.")
        return None, None

    dampener_enabled = input("Is the frequency dampener enabled? (yes/no): ").strip().lower() == 'yes'
    sdr_gain = 50 if dampener_enabled else 'auto'

    sdr = RtlSdr()
    sdr.sample_rate = sample_rate
    sdr.center_freq = center_freq
    sdr.gain = sdr_gain


    # < 10 suitable for strong signal  
    # 10 - 30 Good starting point for most satellite and radio applications
    # > 30 Used for weak signals where boosting is necessary, but it may introduce more noise



    observer = ephem.Observer()
    observer.lat, observer.lon = '26.29680570754119', '-98.2150995148041'
    observer.date = ephem.now()

    samples = []
    start_time = time.time()
    last_doppler_update = start_time
    print("Capturing samples and correcting for Doppler shift...")

    fig, ax = plt.subplots()
    fig.patch.set_facecolor('black') #Set the background color of the figure to black
    ax.set_facecolor('black') #Set the background color of the axes to black
    ax.set_title("Real-Time Signal Power (dB)", color='white') #Set title color to white
    ax.set_xlabel("Time (s)", color='white') # Set ylabel color to white
    ax.set_ylabel("Signal Power (dB)", color='white') #Set title color to white
    ax.tick_params(axis='x', colors='white')  #Set the color of the x-axis ticks to white
    ax.tick_params(axis='y', colors='white') # Set the color of the y-axis ticks to white
    line, = ax.plot([], [], lw=2, color='orange') # Set graph bar color

    # Customize axis labels for X and Y axes
    ax.set_xticks([0, 0.128, 0.256, 0.384, 0.512])  # Set X-axis ticks for time
    ax.set_yticks([-50, -40, -30, -20, -10, 0, 10, 20, 30, 40, 50])  # Set Y-axis ticks for dB values

    animation_running = True  # Flag to track animation state

    def init():
        line.set_data([], [])
        return line,

    def update(frame):
        nonlocal last_doppler_update, animation_running
        current_time = time.time()

        if current_time - start_time >= capture_duration:
            animation_running = False
            return line,

        if not animation_running:
            return line,

        if current_time - last_doppler_update >= 5:  # Doppler interval change if needed
            doppler_shift = calculate_doppler_shift(satellite, observer, center_freq)
            adjusted_center_freq = center_freq + doppler_shift
            sdr.center_freq = adjusted_center_freq
            last_doppler_update = current_time
            print(f"Adjusted frequency: {adjusted_center_freq:.2f} Hz at {current_time - start_time:.2f} seconds")

        new_samples = sdr.read_samples(1024 * 256)
        if len(new_samples) > 0:
            samples.extend(new_samples)

            # Normalize and convert signal magnitude to dB
            normalized_samples = new_samples / np.max(np.abs(new_samples))
            y_data_db = 20 * np.log10(np.abs(normalized_samples) + 1e-6)
            x_data = np.linspace(0, len(samples) / sample_rate, len(y_data_db))

            # Update plot data
            line.set_data(x_data[-len(y_data_db):], y_data_db)

            # Dynamically adjust axes
            ax.set_xlim(max(0, x_data[-1] - 10), x_data[-1])  # Show the last 10 seconds
            ax.set_ylim(min(y_data_db) - 5, max(y_data_db) + 5)  # Adjust y-axis to fit data range

            # Explicitly control y-axis inversion based on dampener usage
            ax.invert_yaxis() if dampener_enabled else ax.yaxis.set_inverted(False)

        return line,

    # Create the animation with a fixed interval
    ani = FuncAnimation(fig, update, init_func=init, blit=True, interval=50, cache_frame_data=False)
    
    # Show the plot and handle cleanup
    try:
        plt.show()
    finally:
        # Ensure cleanup happens even if there's an error
        animation_running = False
        if plt.fignum_exists(fig.number):
            plt.close(fig)

    sdr.close()

    # Calculate SNR
    if samples:
        signal_power = np.mean(np.abs(samples) ** 2)
        noise_power = np.mean(np.abs(samples - np.mean(samples)) ** 2)
        snr = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else float('inf')
        print(f"Estimated SNR: {snr:.2f} dB")

        if snr < 10:
            continue_processing = input("SNR is below 10 dB. Do you want to continue processing? (yes/no): ").strip().lower() == 'yes'
            if not continue_processing:
                print("Exiting due to low SNR.")
                return None, None

    if save_as_wav and samples:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        wav_filename = f'satellite_capture_{timestamp}.wav'
        write_wav_file(wav_filename, sample_rate, samples)

    return np.array(samples), snr










#Demodulate FM signal
def fm_demodulate(signal, chunk_size = 1_000_000):
    """
    Demodulates an FM signal in chunks to handle large signals efficiently.
    
    Args:
        signal: The captured signal.
        chunk_size: Number of samples to process at a time.
        
    Returns:
        Demodulated signal.
    """
    print("Demodulating signal in chunks...")
    signal = np.real(signal)  #Ensure real values for Hilbert transform
    demodulated = []

    for start in range(0, len(signal), chunk_size):
        end = min(start + chunk_size, len(signal))
        print(f"Processing chunk: {start}-{end}")
        
        # Process chunk
        analytic_signal = hilbert(signal[start:end])
        phase = np.unwrap(np.angle(analytic_signal))
        chunk_demodulated = np.diff(phase)

        demodulated.append(chunk_demodulated)

    #Concatenate all chunks
    demodulated = np.concatenate(demodulated)

    # Apply a smoothing filter
    demodulated = np.convolve(demodulated, np.ones(5) / 5, mode='same')

    #Debug: Visualize demodulated signal
    plt.figure(figsize=(12, 4))
    plt.plot(demodulated[:1000])
    plt.title("Demodulated Signal")
    plt.xlabel("Sample Index")
    plt.ylabel("Phase Difference")
    plt.show()

    return demodulated







# Apply a band-pass filter
def band_pass_filter(data, low_cutoff, high_cutoff, sample_rate):
    """
    Applies a band-pass filter to the signal.

    Args:
        data (numpy.ndarray): The input signal to filter.
        low_cutoff (float): Low cutoff frequency in Hz.
        high_cutoff (float): High cutoff frequency in Hz.
        sample_rate (float): Sample rate of the input signal in Hz.

    Returns:
        numpy.ndarray: The filtered signal.
    """
    print("Applying band-pass filter...")
    nyquist_rate = sample_rate / 2.0

    #Validate and normalize cutoff frequencies
    if not (0 < low_cutoff < nyquist_rate) or not (0 < high_cutoff < nyquist_rate):
        raise ValueError(f"Cutoff frequencies must be between 0 and {nyquist_rate}. "
                         f"Received low_cutoff={low_cutoff}, high_cutoff={high_cutoff}.")
    if low_cutoff >= high_cutoff:
        raise ValueError(f"Low cutoff frequency ({low_cutoff}) must be less than high cutoff frequency ({high_cutoff}).")

    normalized_low = low_cutoff / nyquist_rate
    normalized_high = high_cutoff / nyquist_rate

    b, a = butter(5, [normalized_low, normalized_high], btype='band')
    return lfilter(b, a, data)







def resample_signal(signal, original_rate, target_rate):
    """
    Resamples the signal to the target sample rate.

    Args:
        signal (numpy.ndarray): The input signal.
        original_rate (float): Original sample rate in Hz.
        target_rate (float): Target sample rate in Hz.

    Returns:
        numpy.ndarray: Resampled signal.
    """
    if original_rate == target_rate:
        print("Original rate and target rate are the same. No resampling applied.")
        return signal

    print(f"Resampling signal from {original_rate} Hz to {target_rate} Hz...")
    resampled_signal = scipy.signal.resample(signal, int(len(signal) * target_rate / original_rate))
    print(f"Resampling complete. New length: {len(resampled_signal)} samples.")
    return resampled_signal







#Decode the APT signal to extract image data
def decode_apt_signal(demodulated_signal, sample_rate = 2.048e6, initial_line_length = 2080, initial_threshold = 129, max_retries = 5, timeout = 10):
    """
    Attempts to decode the APT signal for NOAA satellites with retries, adjusting line length and sync threshold.
    Includes limited debugging plots for visualizing decoding progress.

    Args:
        demodulated_signal (numpy.ndarray): The demodulated signal to decode.
        sample_rate (float): Sample rate of the signal in Hz.
        initial_line_length (int): Initial expected length of each image line.
        initial_threshold (int): Initial sync pattern threshold.
        max_retries (int): Maximum number of retries with adjusted parameters.
        timeout (int): Timeout in seconds for each decoding attempt.

    Returns:
        numpy.ndarray: Decoded APT image lines as a 2D array, or None if unsuccessful.
    """
    print("Decoding APT signal with retries...")

    line_length = initial_line_length
    threshold = initial_threshold
    plot_signal_once = True  #Flag to plot the rescaled signal only once

    for attempt in range(max_retries):
        print(f"\033[93mAttempt {attempt + 1}/{max_retries}: Using line length {line_length}, threshold {threshold}\033[0m")


        start_time = time.time()
        rescaled_signal = np.interp(
            demodulated_signal,
            (demodulated_signal.min(), demodulated_signal.max()),
            (0, 255)
        ).astype(np.uint8)

        #Debug: Plot the rescaled signal only once
        if plot_signal_once:
            plt.figure(figsize = (12, 4))
            plt.plot(rescaled_signal[:2000], label = "Rescaled Signal")
            plt.axhline(threshold, color = 'r', linestyle = '--', label = "Sync Threshold")
            plt.title("Rescaled Signal")
            plt.xlabel("Sample Index")
            plt.ylabel("Amplitude")
            plt.legend()
            plt.show()
            plot_signal_once = False  #Ensure this plot is not shown again

        image_lines = []
        current_line = []
        sync_locations = []

        for i in range(len(rescaled_signal)):
            if time.time() - start_time > timeout:
                print("Decoding timed out.")
                break

            if rescaled_signal[i] > threshold:
                sync_locations.append(i)
                if current_line and len(current_line) == line_length:
                    image_lines.append(current_line)
                current_line = []
            current_line.append(rescaled_signal[i])

        #Debug: Plot sync pulse locations for the first attempt
        if attempt == 0:
            plt.figure(figsize = (12, 4))
            plt.plot(rescaled_signal[:2000], label = "Rescaled Signal")
            for loc in sync_locations[:10]:  #Show only the first 10 sync pulses
                plt.axvline(loc, color = 'g', linestyle = '--', alpha = 0.5, label = "Sync Pulse" if loc == sync_locations[0] else "") #Print the first 10 locations for inspection
            plt.title("Sync Pulse Locations")
            plt.xlabel("Sample Index")
            plt.ylabel("Amplitude")
            plt.legend()
            plt.show()

        print(f"Detected {len(sync_locations)} potential sync pulses at locations: {sync_locations[:10]}...")

        if image_lines:
            try:
                image_array = np.array(image_lines)
                print(f"Extracted {len(image_lines)} lines for the APT image.")

                #Debug: Show a preview of the decoded image for the first success
                plt.figure(figsize=(10, 6))
                plt.imshow(image_array, cmap = 'gray', aspect = 'auto')
                plt.title(f"Decoded Image Lines (Attempt {attempt + 1})")
                plt.axis('off')
                plt.show()

                return image_array  #Return the decoded image if successful
            except ValueError:
                print("Error: Inconsistent line lengths detected. Retrying with adjusted parameters.")

        #Adjust parameters for the next attempt
        line_length = max(2060, min(2100, line_length + (-10 if attempt % 2 == 0 else 10)))
        threshold = max(100, min(200, threshold - 10))

    print("Decoding failed after all retries.")
    return None  #Return None if all attempts fail







#Create and save the image from decoded APT lines
def create_image_from_lines(image_lines):
    """
    Creates and saves an image from the decoded APT lines.
    
    Args:
        image_lines: A 2D array representing the image.
    """
    print("Creating image from decoded APT lines...")
    clahe = cv2.createCLAHE(clipLimit = 2.0, tileGridSize = (8, 8))
    image_data = clahe.apply(image_lines)
    img = Image.fromarray(image_data).convert('L')

    #Debug: Show image preview
    plt.figure(figsize = (10, 6))
    plt.imshow(img, cmap = 'gray')
    plt.title("Preview of Decoded APT Image")
    plt.axis('off')
    plt.show()

    #Enhance contrast
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.5)

    #Save the image
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'satellite_image_{timestamp}.png'
    img.save(filename)
    print(f"Image saved as '{filename}'.")







#Main function 
if __name__ == "__main__":

    #print()
    #print("\033[94m=== Project: Jacobs Ladder ===\033[0m")

    #Ask the user if they want to just record audio without processing
    just_record_audio = input("Do you want to just record audio without processing it? (yes/no): ").strip().lower() == 'yes'

    if just_record_audio:
        save_as_wav = True  #Always save as WAV when just recording
        center_freq, satellite = get_next_satellite_frequency()  # Get both the frequency and satellite object

        if center_freq is None or satellite is None:
            print("No satellite frequency or satellite object found. Exiting.")
            exit()

        print(f"Recording audio for the default duration at {center_freq / 1e6:.3f} MHz...")

        # Perform the recording using the default capture duration
        sample_rate = 2.048e6  # SDR sample rate
        samples, snr = capture_samples(
            sample_rate = sample_rate,
            center_freq = center_freq,
            save_as_wav = save_as_wav,
            satellite = satellite  #Pass the satellite object
        )

        if samples is None or len(samples) == 0:
            print("Error: No samples recorded. Exiting.")
            exit()

        print("\033[92mAudio recording complete. File saved successfully.\033[0m")
        print("Stopping after audio capture as requested.")
        exit()

    #Otherwise, continue with the rest of the processing workflow
    use_existing_wav = input("Do you want to process an existing WAV file? (yes/no): ").strip().lower() == 'yes'

    if use_existing_wav:
        #Process an existing WAV file
        wav_path = input("Enter the path to the WAV file: ").strip()
        try:
            samples, sample_rate = read_wav_file(wav_path)
        except Exception as e:
            print(f"Error reading WAV file: {e}")
            exit()

        if samples is None or len(samples) == 0:
            print("Error: WAV file contains no valid samples. Exiting.")
            exit()

        print(f"Read WAV file with sample rate: {sample_rate} Hz.")

        #Resample the signal before demodulation
        target_sample_rate = 2.048e6  # Standard sample rate for NOAA APT
        samples = resample_signal(samples, sample_rate, target_sample_rate)
        sample_rate = target_sample_rate

        #Demodulate the signal
        demodulated_signal = fm_demodulate(samples)

    else:
        #Capture live SDR data
        save_as_wav = input("Do you want to save the captured samples as a WAV file? (yes/no): ").strip().lower() == 'yes'
        center_freq, satellite = get_next_satellite_frequency()  #Get both the frequency and satellite object

        if center_freq is None or satellite is None:
            print("No satellite available for processing. Exiting script.")
            exit()

        print(f"Tuning to frequency {center_freq / 1e6:.3f} MHz...")

        sample_rate = 2.048e6  #SDR sample rate
        samples, snr = capture_samples(
            sample_rate = sample_rate,
            center_freq = center_freq,
            save_as_wav = save_as_wav,
            satellite = satellite  #Pass the satellite object
        )

        if samples is None or len(samples) == 0:
            print("Error: No samples captured. Exiting.")
            exit()

        print(f"Captured signal with SNR: {snr:.2f} dB.")
        if snr < 10:
            proceed = input("SNR is below 10 dB. Are you sure you want to continue processing? The process cannot be stopped after this point. (yes/no): ").strip().lower()
            if proceed != 'yes':
                print("Exiting due to low SNR.")
                exit()

        print()
        print("\033[94m=== Starting APT Signal Processing ===\033[0m")

        #Demodulate the signal
        demodulated_signal = fm_demodulate(samples)

    #Validate the demodulated signal
    if demodulated_signal is None or not np.isfinite(demodulated_signal).all():
        print("Error: Demodulated signal contains invalid values (NaN or Inf). Exiting.")
        exit()

    print("Demodulated signal validated successfully.")

    #Apply band-pass filter
    try:
        filtered_signal = band_pass_filter(demodulated_signal, 20e3, 50e3, sample_rate)
    except ValueError as e:
        print(f"Error applying band-pass filter: {e}")
        exit()

    #Decode the APT signal
    apt_image_data = decode_apt_signal(
        filtered_signal,
        sample_rate = sample_rate,
        initial_line_length = 2080,
        initial_threshold = 129,  #(sync threshold) Adjust this value as needed (150) 0-255 |: lower for weaker signals higher for stronger
        max_retries = 10, #Allowed retries
        timeout = 10
    )

    if apt_image_data is not None and len(apt_image_data) > 0:
        print(f"Decoded {len(apt_image_data)} lines for the image.")
        create_image_from_lines(apt_image_data)
    else:
        print("No valid APT image lines were fully detected. Attempting to create an image from partial data...")
        partial_data = np.zeros((1, 2080), dtype = np.uint8) if apt_image_data is None else apt_image_data
        create_image_from_lines(partial_data)

    print("\033[92m=== Processing Complete. ===\033[0m")
