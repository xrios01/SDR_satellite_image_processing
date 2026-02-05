from PyQt5.QtCore import QObject, pyqtSignal, QThread
import numpy as np
import new_Satellite_image_processing_gui as sip
import time
import os
from datetime import datetime
import ephem

class CaptureThread(QThread):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.running = True
        
    def run(self):
        try:
            # Get satellite frequency and object
            center_freq, satellite = sip.get_next_satellite_frequency(self.settings['satellite'])
            if center_freq is None or satellite is None:
                self.parent().status_updated.emit("No satellite available")
                return
                
            # Update satellite info
            self.parent().update_satellite_info(self.settings['satellite'])
                
            # Capture samples
            samples, snr = sip.capture_samples(
                sample_rate=self.settings['sample_rate'],
                capture_duration=self.settings['duration'],
                center_freq=center_freq,
                save_as_wav=self.settings['save_wav'],
                satellite=satellite,
                gain=int(self.settings['gain']),  # Convert gain to integer
                plot_callback=self.parent().data_updated.emit,
                signal_quality_callback=self.parent().signal_quality_updated.emit
            )
            
            if samples is not None:
                # Process the signal
                demodulated_signal = sip.fm_demodulate(
                    samples,
                    plot_callback=self.parent().data_updated.emit
                )
                filtered_signal = sip.band_pass_filter(demodulated_signal, 20e3, 50e3, self.settings['sample_rate'])
                
                # Decode APT signal
                apt_image_data = sip.decode_apt_signal(
                    filtered_signal,
                    sample_rate=self.settings['sample_rate'],
                    initial_line_length=self.settings['line_length'],
                    initial_threshold=self.settings['threshold'],
                    plot_callback=self.parent().data_updated.emit
                )
                
                if apt_image_data is not None:
                    # Apply image enhancements
                    enhanced_image = sip.enhance_image(
                        apt_image_data,
                        contrast=self.settings['contrast'],
                        brightness=self.settings['brightness']
                    )
                    self.parent().image_updated.emit(enhanced_image)
                else:
                    self.parent().status_updated.emit("Failed to decode APT signal")
            else:
                self.parent().status_updated.emit("Failed to capture samples")
                    
        except Exception as e:
            self.parent().status_updated.emit(f"Error: {str(e)}")
            print(f"Error in capture thread: {str(e)}")  # Add print for debugging
            
    def stop(self):
        self.running = False

class BackendHandler(QObject):
    data_updated = pyqtSignal(list)
    status_updated = pyqtSignal(str)
    image_updated = pyqtSignal(np.ndarray)
    signal_quality_updated = pyqtSignal(float, float, float)
    satellite_info_updated = pyqtSignal(dict)
    
    def __init__(self, parent=None):
        super(BackendHandler, self).__init__(parent)
        self.capture_thread = None
        
    def update_satellite_info(self, satellite_name):
        try:
            center_freq, satellite = sip.get_next_satellite_frequency(satellite_name)
            if satellite is not None:
                observer = ephem.Observer()
                observer.lat, observer.lon = '26.29680570754119', '-98.2150995148041'
                observer.date = ephem.now()
                
                next_pass = observer.next_pass(satellite)
                max_elevation = np.degrees(float(next_pass[5]))
                duration = (next_pass[2] - next_pass[0]) * 24 * 60  # Duration in minutes
                
                info = {
                    'name': satellite_name,
                    'next_pass': next_pass[0].datetime().strftime("%Y-%m-%d %H:%M:%S"),
                    'max_elevation': max_elevation,
                    'duration': f"{duration:.1f} minutes"
                }
                self.satellite_info_updated.emit(info)
        except Exception as e:
            self.status_updated.emit(f"Error updating satellite info: {str(e)}")
        
    def start_capture(self, settings):
        self.status_updated.emit("Starting capture...")
        self.capture_thread = CaptureThread(settings, self)
        self.capture_thread.start()
        
    def stop_capture(self):
        if self.capture_thread and self.capture_thread.isRunning():
            self.capture_thread.stop()
            self.capture_thread.wait()
            self.status_updated.emit("Capture stopped")
            
    def process_file(self, file_path):
        try:
            self.status_updated.emit("Processing file...")
            
            # Read WAV file
            samples, sample_rate = sip.read_wav_file(file_path)
            
            if samples is not None:
                # Process the signal
                demodulated_signal = sip.fm_demodulate(
                    samples,
                    plot_callback=self.data_updated.emit
                )
                filtered_signal = sip.band_pass_filter(demodulated_signal, 20e3, 50e3, sample_rate)
                
                # Decode APT signal
                apt_image_data = sip.decode_apt_signal(
                    filtered_signal,
                    sample_rate=sample_rate,
                    initial_line_length=2080,
                    initial_threshold=129,
                    plot_callback=self.data_updated.emit
                )
                
                if apt_image_data is not None:
                    self.image_updated.emit(apt_image_data)
                    self.status_updated.emit("Processing complete")
                else:
                    self.status_updated.emit("Failed to decode image")
            else:
                self.status_updated.emit("Failed to read WAV file")
                
        except Exception as e:
            self.status_updated.emit(f"Error processing file: {str(e)}")
