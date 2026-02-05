from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                            QPushButton, QLabel, QComboBox, QSpinBox, 
                            QDoubleSpinBox, QCheckBox, QFileDialog, QMessageBox,
                            QProgressBar, QGroupBox, QGridLayout, QSlider,
                            QDateTimeEdit, QCalendarWidget)
from PyQt5.QtCore import Qt, QTimer, QDateTime
import pyqtgraph as pg
import numpy as np
from backend import BackendHandler
import sys
from PIL import Image

class MainWindow(QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.setWindowTitle("Satellite Image Processing")
        self.setGeometry(100, 100, 1400, 900)
        
        self.backend = BackendHandler()
        self.backend.data_updated.connect(self.update_plot)
        self.backend.status_updated.connect(self.update_status)
        self.backend.image_updated.connect(self.update_image)
        self.backend.signal_quality_updated.connect(self.update_signal_quality)
        self.backend.satellite_info_updated.connect(self.update_satellite_info)
        
        self.setup_ui()
        
    def setup_ui(self):
        # Main widget and layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)
        
        # Left panel for controls
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # Satellite information group
        sat_info_group = QGroupBox("Satellite Information")
        sat_info_layout = QGridLayout()
        
        self.sat_name_label = QLabel("Selected Satellite: None")
        self.next_pass_label = QLabel("Next Pass: Not calculated")
        self.max_elevation_label = QLabel("Max Elevation: --")
        self.pass_duration_label = QLabel("Pass Duration: --")
        
        sat_info_layout.addWidget(self.sat_name_label, 0, 0, 1, 2)
        sat_info_layout.addWidget(self.next_pass_label, 1, 0, 1, 2)
        sat_info_layout.addWidget(self.max_elevation_label, 2, 0, 1, 2)
        sat_info_layout.addWidget(self.pass_duration_label, 3, 0, 1, 2)
        
        sat_info_group.setLayout(sat_info_layout)
        left_layout.addWidget(sat_info_group)
        
        # Satellite selection group
        sat_group = QGroupBox("Satellite Selection")
        sat_layout = QGridLayout()
        
        self.sat_combo = QComboBox()
        self.sat_combo.addItems(["NOAA 15", "NOAA 18", "NOAA 19"])
        self.sat_combo.currentTextChanged.connect(self.satellite_selected)
        sat_layout.addWidget(QLabel("Satellite:"), 0, 0)
        sat_layout.addWidget(self.sat_combo, 0, 1)
        
        self.tle_source_combo = QComboBox()
        self.tle_source_combo.addItems(["Online", "Local"])
        sat_layout.addWidget(QLabel("TLE Source:"), 1, 0)
        sat_layout.addWidget(self.tle_source_combo, 1, 1)
        
        sat_group.setLayout(sat_layout)
        left_layout.addWidget(sat_group)
        
        # Signal quality group
        signal_group = QGroupBox("Signal Quality")
        signal_layout = QGridLayout()
        
        self.snr_label = QLabel("SNR: -- dB")
        self.signal_strength_label = QLabel("Signal Strength: --")
        self.doppler_label = QLabel("Doppler Shift: -- kHz")
        
        signal_layout.addWidget(self.snr_label, 0, 0, 1, 2)
        signal_layout.addWidget(self.signal_strength_label, 1, 0, 1, 2)
        signal_layout.addWidget(self.doppler_label, 2, 0, 1, 2)
        
        signal_group.setLayout(signal_layout)
        left_layout.addWidget(signal_group)
        
        # Capture settings group
        capture_group = QGroupBox("Capture Settings")
        capture_layout = QGridLayout()
        
        self.sample_rate_spin = QDoubleSpinBox()
        self.sample_rate_spin.setRange(1.0, 3.0)
        self.sample_rate_spin.setValue(2.048)
        self.sample_rate_spin.setSuffix(" MHz")
        capture_layout.addWidget(QLabel("Sample Rate:"), 0, 0)
        capture_layout.addWidget(self.sample_rate_spin, 0, 1)
        
        self.duration_spin = QSpinBox()
        self.duration_spin.setRange(10, 600)
        self.duration_spin.setValue(30)
        self.duration_spin.setSuffix(" s")
        capture_layout.addWidget(QLabel("Duration:"), 1, 0)
        capture_layout.addWidget(self.duration_spin, 1, 1)
        
        self.gain_spin = QSpinBox()
        self.gain_spin.setRange(0, 49)
        self.gain_spin.setValue(0)
        self.gain_spin.setSuffix(" dB")
        capture_layout.addWidget(QLabel("Gain:"), 2, 0)
        capture_layout.addWidget(self.gain_spin, 2, 1)
        
        self.save_wav_check = QCheckBox("Save as WAV")
        self.save_wav_check.setChecked(True)
        capture_layout.addWidget(self.save_wav_check, 3, 0, 1, 2)
        
        capture_group.setLayout(capture_layout)
        left_layout.addWidget(capture_group)
        
        # Processing settings group
        process_group = QGroupBox("Processing Settings")
        process_layout = QGridLayout()
        
        self.threshold_spin = QSpinBox()
        self.threshold_spin.setRange(100, 200)
        self.threshold_spin.setValue(129)
        process_layout.addWidget(QLabel("Sync Threshold:"), 0, 0)
        process_layout.addWidget(self.threshold_spin, 0, 1)
        
        self.line_length_spin = QSpinBox()
        self.line_length_spin.setRange(2060, 2100)
        self.line_length_spin.setValue(2080)
        process_layout.addWidget(QLabel("Line Length:"), 1, 0)
        process_layout.addWidget(self.line_length_spin, 1, 1)
        
        process_group.setLayout(process_layout)
        left_layout.addWidget(process_group)
        
        # Image enhancement group
        enhance_group = QGroupBox("Image Enhancement")
        enhance_layout = QGridLayout()
        
        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setRange(0, 200)
        self.contrast_slider.setValue(100)
        enhance_layout.addWidget(QLabel("Contrast:"), 0, 0)
        enhance_layout.addWidget(self.contrast_slider, 0, 1)
        
        self.brightness_slider = QSlider(Qt.Horizontal)
        self.brightness_slider.setRange(0, 200)
        self.brightness_slider.setValue(100)
        enhance_layout.addWidget(QLabel("Brightness:"), 1, 0)
        enhance_layout.addWidget(self.brightness_slider, 1, 1)
        
        enhance_group.setLayout(enhance_layout)
        left_layout.addWidget(enhance_group)
        
        # Control buttons
        self.start_button = QPushButton("Start Capture")
        self.start_button.clicked.connect(self.start_capture)
        left_layout.addWidget(self.start_button)
        
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_capture)
        self.stop_button.setEnabled(False)
        left_layout.addWidget(self.stop_button)
        
        self.process_button = QPushButton("Process File")
        self.process_button.clicked.connect(self.process_file)
        left_layout.addWidget(self.process_button)
        
        self.save_image_button = QPushButton("Save Image")
        self.save_image_button.clicked.connect(self.save_image)
        left_layout.addWidget(self.save_image_button)
        
        # Status display
        self.status_label = QLabel("Ready")
        left_layout.addWidget(self.status_label)
        
        self.progress_bar = QProgressBar()
        left_layout.addWidget(self.progress_bar)
        
        # Add stretch to push everything to the top
        left_layout.addStretch()
        
        # Right panel for visualization
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # Signal plot
        self.signal_plot = pg.PlotWidget()
        self.signal_plot.setBackground('k')
        self.signal_plot.setLabel('left', 'Signal Power (dB)')
        self.signal_plot.setLabel('bottom', 'Time (s)')
        right_layout.addWidget(self.signal_plot)
        
        # Image display
        self.image_plot = pg.PlotWidget()
        self.image_plot.setBackground('k')
        right_layout.addWidget(self.image_plot)
        
        # Add panels to main layout
        layout.addWidget(left_panel, 1)
        layout.addWidget(right_panel, 2)
        
    def satellite_selected(self, satellite_name):
        self.backend.update_satellite_info(satellite_name)
        
    def start_capture(self):
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.process_button.setEnabled(False)
        
        settings = {
            'satellite': self.sat_combo.currentText(),
            'tle_source': self.tle_source_combo.currentText(),
            'sample_rate': self.sample_rate_spin.value() * 1e6,
            'duration': self.duration_spin.value(),
            'gain': self.gain_spin.value(),
            'save_wav': self.save_wav_check.isChecked(),
            'threshold': self.threshold_spin.value(),
            'line_length': self.line_length_spin.value(),
            'contrast': self.contrast_slider.value() / 100.0,
            'brightness': self.brightness_slider.value() / 100.0
        }
        
        self.backend.start_capture(settings)
        
    def stop_capture(self):
        self.backend.stop_capture()
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.process_button.setEnabled(True)
        
    def process_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select WAV File", "", "WAV Files (*.wav)"
        )
        if file_path:
            self.backend.process_file(file_path)
            
    def save_image(self):
        if hasattr(self, 'current_image'):
            file_path, _ = QFileDialog.getSaveFileName(
                self, "Save Image", "", "PNG Files (*.png);;JPEG Files (*.jpg)"
            )
            if file_path:
                self.current_image.save(file_path)
                self.status_label.setText(f"Image saved as {file_path}")
            
    def update_plot(self, data):
        self.signal_plot.clear()
        if data:
            x_data = [point[0] for point in data]
            y_data = [point[1] for point in data]
            
            # Ensure data is within reasonable bounds
            y_min = max(-150, min(y_data))  # Limit minimum to -150 dB
            y_max = min(50, max(y_data))    # Limit maximum to 50 dB
            
            # Calculate safe view ranges
            x_view_max = max(0, x_data[-1] - 10)
            x_view_min = max(0, x_view_max - 10)
            y_padding = (y_max - y_min) * 0.1  # 10% padding
            
            self.signal_plot.plot(x_data, y_data, pen='#FFA500')
            self.signal_plot.setXRange(x_view_min, x_data[-1])
            self.signal_plot.setYRange(y_min - y_padding, y_max + y_padding)
            
            # Disable auto-range to prevent recalculation
            self.signal_plot.enableAutoRange(False)
        
    def update_status(self, status):
        self.status_label.setText(status)
        
    def update_image(self, image_data):
        self.image_plot.clear()
        img = pg.ImageItem(image_data)
        self.image_plot.addItem(img)
        self.image_plot.setAspectLocked(True)
        self.current_image = Image.fromarray(image_data)
        
    def update_signal_quality(self, snr, signal_strength, doppler_shift):
        self.snr_label.setText(f"SNR: {snr:.1f} dB")
        self.signal_strength_label.setText(f"Signal Strength: {signal_strength:.1f}")
        self.doppler_label.setText(f"Doppler Shift: {doppler_shift/1e3:.1f} kHz")
        
    def update_satellite_info(self, info):
        self.sat_name_label.setText(f"Selected Satellite: {info['name']}")
        self.next_pass_label.setText(f"Next Pass: {info['next_pass']}")
        self.max_elevation_label.setText(f"Max Elevation: {info['max_elevation']:.1f}°")
        self.pass_duration_label.setText(f"Pass Duration: {info['duration']}")
        
    def closeEvent(self, event):
        self.backend.stop_capture()
        event.accept()
