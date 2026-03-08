"""Simplified handwriting recognition app using EasyOCR.

This is the original single-model version of the inscribe app.
For the full multi-model version with a modern UI, see app.py.
"""

import cv2
import easyocr
import sys
from PyQt5.QtWidgets import (QApplication, QMainWindow, QLabel, QTextEdit,
                             QPushButton, QVBoxLayout, QWidget, QHBoxLayout)
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QFont
from PyQt5.QtCore import QTimer, Qt, QRect
import numpy as np

# Initialize the EasyOCR reader for English text.
# This is created once at module level so it’s shared across all frames.
reader = easyocr.Reader(['en'])


class HandwritingRecognitionApp(QMainWindow):
    """Minimal handwriting recognition window with a live webcam feed.

    Layout: video feed on the left, recognized text + controls on the right.
    Uses EasyOCR to detect and read handwritten text in real time.
    """

    def __init__(self):
        super().__init__()

        self.setWindowTitle("AI Handwriting Recognition")
        self.setGeometry(100, 100, 1200, 600)

        # Dark-themed stylesheet for the UI
        self.setStyleSheet("""
            QMainWindow {
                background-color: #171e30;
            }
            QTextEdit {
                background-color: #131c31;
                color: #d4d6ff;
                border: 4px solid #5c6bff;
                border-radius: 15px;
                font: 22pt 'Trebuchet MS';

            }
            QPushButton#start_stop_button {
                background-color: #7587ff;
                color: #1f283e;
                font: 16pt 'Trebuchet MS';
                border: none;
                border-radius: 10px;
                margin: 5px 2px;
                padding: 10px 50px;
            }
            QPushButton#start_stop_button:hover {
                background-color: #8796ff;
            }

            QPushButton#exit_button {
                background-color: #8292ff;
                color: #1f283e;
                font: 16pt 'Trebuchet MS';
                border: none;
                border-radius: 10px;
                margin: 5px 2px;
                padding: 10px 50px;
            }
            QPushButton#exit_button:hover {
                background-color: #98a4ff;
            }

            QLabel {
                background-color: #1e1e2e;
                border: 1px solid #6272a4;
            }
        """)

        # Whether the live camera feed is actively updating
        self.video_running = True
        self.initUI()

    def initUI(self):
        """Build the two-column layout: video feed (left) and text output (right)."""
        self.central_widget = QWidget(self)
        self.setCentralWidget(self.central_widget)

        # Top-level horizontal split: video | text + buttons
        self.main_layout = QHBoxLayout()
        self.video_layout = QVBoxLayout()
        self.text_layout = QVBoxLayout()

        # Webcam video feed display (fixed 640×480)
        self.video_label = QLabel(self)
        self.video_label.setFixedSize(640, 480)
        self.video_layout.addWidget(self.video_label, alignment=Qt.AlignCenter)

        # Read-only text area showing the recognized words
        self.text_field = QTextEdit(self)
        self.text_field.setReadOnly(True)
        self.text_layout.addWidget(self.text_field)

        # Control buttons
        buttons_layout = QHBoxLayout()

        # Toggle button to start/stop the live video feed
        self.start_stop_button = QPushButton("Stop Video", self)
        self.start_stop_button.setObjectName("start_stop_button")
        self.start_stop_button.setFixedSize(250, 60)
        self.start_stop_button.clicked.connect(self.toggle_video_feed)
        buttons_layout.addWidget(self.start_stop_button)

        # Exit button to close the application
        self.exit_button = QPushButton("Exit", self)
        self.exit_button.setObjectName("exit_button")
        self.exit_button.setFixedSize(250, 60)
        self.exit_button.clicked.connect(self.close)
        buttons_layout.addWidget(self.exit_button)

        self.text_layout.addLayout(buttons_layout)

        # Combine left (video) and right (text + buttons) panels
        self.main_layout.addLayout(self.video_layout)
        self.main_layout.addLayout(self.text_layout)
        self.central_widget.setLayout(self.main_layout)

        # Open the default camera (index 0)
        self.cap = cv2.VideoCapture(0)

        # Timer drives the video feed; fires every 10 ms (~100 fps target)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_video_feed)
        self.timer.start(10)

    def recognize_text(self, frame):
        """Run EasyOCR on *frame*, draw bounding boxes, and update the text panel.

        Args:
            frame: An RGB numpy array (the frame is modified in-place with
                   green bounding boxes and text labels).

        Returns:
            The annotated frame.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        results = reader.readtext(gray)
        recognized_text = ""

        for (bbox, text, _) in results:
            # Draw a green polygon around each detected word
            pts = np.array(bbox, dtype=np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.putText(frame, text, (pts[0][0], pts[0][1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 5)

            recognized_text += text + ' '

        # Replace the text panel contents with the latest recognition result
        self.text_field.clear()
        self.text_field.append(recognized_text.strip())

        return frame

    def update_video_feed(self):
        """Timer callback: grab a frame, run OCR, and display the annotated result."""
        ret, frame = self.cap.read()
        if ret:
            # Convert BGR (OpenCV default) -> RGB (Qt display format)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Run OCR and overlay bounding boxes
            frame_with_boxes = self.recognize_text(frame)

            # Convert the numpy array to a QImage and scale it into the label
            h, w, ch = frame_with_boxes.shape
            bytes_per_line = ch * w
            convert_to_Qt_format = QImage(frame_with_boxes.data, w, h, bytes_per_line, QImage.Format_RGB888)
            p = convert_to_Qt_format.scaled(640, 480, Qt.KeepAspectRatio)

            self.video_label.setPixmap(QPixmap.fromImage(p))

    def toggle_video_feed(self):
        """Start or stop the live webcam feed (toggled by the Start/Stop button)."""
        self.video_running = not self.video_running
        if self.video_running:
            self.timer.start(10)
            self.start_stop_button.setText("Stop Video")
        else:
            self.timer.stop()
            self.start_stop_button.setText("Start Video")

    def closeEvent(self, event):
        """Clean up the camera and any OpenCV windows before the app exits."""
        self.cap.release()
        cv2.destroyAllWindows()
        event.accept()


# Run the application
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = HandwritingRecognitionApp()
    window.show()
    sys.exit(app.exec_())

