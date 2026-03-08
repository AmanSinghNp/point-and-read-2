import os
import sys

# ── Early Environment Setup ──────────────────────────────────────
# These environment variables MUST be set before importing cv2, numpy,
# torch, or any library that loads OpenMP. They prevent crashes caused
# by multiple OpenMP runtimes being loaded at the same time on Windows.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

# Default Tesseract binary location for the UB-Mannheim Windows installer.
# Used later when the Tesseract OCR engine is selected by the user.
_TESSERACT_CMD = os.path.join(
    os.environ.get("LOCALAPPDATA", ""),
    "Programs", "Tesseract-OCR", "tesseract.exe",
)

# On Windows, register the torch DLL directory early so that cv2/numpy
# don't accidentally load a conflicting OpenMP runtime first.
if sys.platform == "win32":
    try:
        import torch
        _torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(_torch_lib):
            os.add_dll_directory(_torch_lib)
            if _torch_lib not in os.environ.get("PATH", ""):
                os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")
    except ImportError:
        pass  # torch is optional; only needed for Hybrid (TrOCR) mode

# ── Core Imports ─────────────────────────────────────────────────
import cv2
import numpy as np
from PIL import Image
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QTextEdit, QPushButton,
    QVBoxLayout, QWidget, QHBoxLayout, QComboBox, QMessageBox,
    QFileDialog, QSpinBox, QSplitter, QStatusBar, QFrame,
    QGraphicsDropShadowEffect, QSizePolicy,
)
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor
from PyQt5.QtCore import QTimer, Qt


# ── Theme ────────────────────────────────────────────────────────
THEME = """
    /* ── Global ─────────────────────────────── */
    QMainWindow {
        background: qlineargradient(
            x1:0, y1:0, x2:1, y2:1,
            stop:0 #0b0f19, stop:0.5 #0f1628, stop:1 #0b0f19
        );
    }
    QWidget {
        color: #c8cfe6;
        font-family: 'Segoe UI Variable Display', 'Segoe UI', 'Helvetica Neue';
    }

    /* ── Header ─────────────────────────────── */
    QLabel#headerTitle {
        font-size: 22px;
        font-weight: 700;
        color: #e8ecf4;
        letter-spacing: 1px;
        background: transparent;
        border: none;
    }
    QLabel#headerAccent {
        font-size: 22px;
        font-weight: 700;
        color: #00d4aa;
        background: transparent;
        border: none;
    }
    QLabel#headerSubtitle {
        font-size: 11px;
        font-weight: 400;
        color: #5a6580;
        background: transparent;
        border: none;
        padding-left: 2px;
    }

    /* ── Selector Labels ────────────────────── */
    QLabel#selectorLabel {
        font-size: 11px;
        font-weight: 600;
        color: #5a6580;
        text-transform: uppercase;
        letter-spacing: 1px;
        background: transparent;
        border: none;
        padding: 0;
    }

    /* ── ComboBox ────────────────────────────── */
    QComboBox {
        background: #151d30;
        color: #c8cfe6;
        border: 1px solid #1e2a42;
        border-radius: 6px;
        padding: 6px 12px;
        font-size: 13px;
        font-weight: 500;
        min-width: 140px;
    }
    QComboBox:hover {
        border-color: #00d4aa;
    }
    QComboBox:focus {
        border-color: #00d4aa;
        outline: none;
    }
    QComboBox::drop-down {
        border: none;
        width: 22px;
    }
    QComboBox::down-arrow {
        image: none;
        border-left: 4px solid transparent;
        border-right: 4px solid transparent;
        border-top: 5px solid #5a6580;
        margin-right: 8px;
    }
    QComboBox QAbstractItemView {
        background: #151d30;
        color: #c8cfe6;
        border: 1px solid #1e2a42;
        selection-background-color: #00d4aa;
        selection-color: #0b0f19;
        outline: none;
    }

    /* ── SpinBox ─────────────────────────────── */
    QSpinBox {
        background: #151d30;
        color: #c8cfe6;
        border: 1px solid #1e2a42;
        border-radius: 6px;
        padding: 6px 10px;
        font-size: 13px;
        font-weight: 500;
    }
    QSpinBox:hover {
        border-color: #00d4aa;
    }
    QSpinBox::up-button, QSpinBox::down-button {
        background: #1e2a42;
        border: none;
        width: 16px;
    }
    QSpinBox::up-button:hover, QSpinBox::down-button:hover {
        background: #00d4aa;
    }

    /* ── Video Panel ─────────────────────────── */
    QLabel#videoLabel {
        background: #080c14;
        border: 1px solid #1a2236;
        border-radius: 8px;
    }

    /* ── Section Labels ──────────────────────── */
    QLabel#sectionLabel {
        font-size: 11px;
        font-weight: 700;
        color: #3d4b66;
        text-transform: uppercase;
        letter-spacing: 2px;
        background: transparent;
        border: none;
        padding: 0 0 4px 2px;
    }

    /* ── Text Output ─────────────────────────── */
    QTextEdit#outputField {
        background: #0d1220;
        color: #e0e6f0;
        border: 1px solid #1a2236;
        border-radius: 8px;
        font-family: 'Cascadia Code', 'Consolas', 'Fira Code', monospace;
        font-size: 16px;
        line-height: 1.6;
        padding: 16px;
        selection-background-color: #00d4aa;
        selection-color: #0b0f19;
    }

    /* ── Buttons: default ────────────────────── */
    QPushButton {
        background: #151d30;
        color: #c8cfe6;
        border: 1px solid #1e2a42;
        border-radius: 6px;
        padding: 9px 18px;
        font-size: 13px;
        font-weight: 600;
        letter-spacing: 0.3px;
    }
    QPushButton:hover {
        background: #1e2a42;
        border-color: #00d4aa;
        color: #e8ecf4;
    }
    QPushButton:pressed {
        background: #00d4aa;
        color: #0b0f19;
        border-color: #00d4aa;
    }

    /* ── Primary action buttons ──────────────── */
    QPushButton#btnSnap {
        background: #00d4aa;
        color: #0b0f19;
        border: none;
        font-weight: 700;
    }
    QPushButton#btnSnap:hover {
        background: #00eabb;
    }
    QPushButton#btnSnap:pressed {
        background: #00b892;
    }

    QPushButton#btnUpload {
        background: transparent;
        color: #00d4aa;
        border: 1px solid #00d4aa;
    }
    QPushButton#btnUpload:hover {
        background: rgba(0, 212, 170, 0.1);
    }
    QPushButton#btnUpload:pressed {
        background: #00d4aa;
        color: #0b0f19;
    }

    QPushButton#btnStartStop {
        background: #151d30;
        border: 1px solid #1e2a42;
    }

    QPushButton#btnExit {
        background: transparent;
        color: #5a6580;
        border: 1px solid #1e2a42;
    }
    QPushButton#btnExit:hover {
        border-color: #e05252;
        color: #e05252;
    }

    /* ── Splitter ────────────────────────────── */
    QSplitter::handle {
        background: #1a2236;
        width: 2px;
        margin: 20px 6px;
    }
    QSplitter::handle:hover {
        background: #00d4aa;
    }

    /* ── Status Bar ──────────────────────────── */
    QStatusBar {
        background: #080c14;
        color: #3d4b66;
        font-size: 11px;
        font-weight: 500;
        border-top: 1px solid #1a2236;
        padding: 2px 12px;
    }

    /* ── Panels ──────────────────────────────── */
    QFrame#leftPanel, QFrame#rightPanel {
        background: transparent;
        border: none;
    }
"""


class HandwritingRecognitionApp(QMainWindow):
    """Main application window for live handwriting OCR.

    Layout: horizontal split — live webcam feed on the left,
    recognized text output on the right.  Supports four OCR
    back-ends that can be switched at runtime via a dropdown:
      0 - EasyOCR
      1 - Hybrid (EasyOCR detector + TrOCR recognizer)
      2 - PaddleOCR
      3 - Tesseract
    """

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Handwriting Recognition")
        self.setMinimumSize(1100, 650)
        self.resize(1320, 740)

        # Whether the live camera feed is actively updating
        self.video_running = True

        # OCR back-ends — each is loaded lazily on first use so
        # startup stays fast and unused engines never consume memory.
        self.easyocr_reader = None
        self.paddle_reader = None
        self.trocr_processor = None
        self.trocr_model = None
        self.trocr_device = None
        self.tesseract_available = False

        self.setStyleSheet(THEME)
        self._build_ui()

    # ── UI Construction ──────────────────────────────────────────
    def _build_ui(self):
        """Assemble the full window layout, wire up signals, and start the video timer."""
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 8)
        root.setSpacing(10)

        # ── Header Row ───────────────────────────────────────────
        # Top bar: app title on the left, camera & model selectors on the right.
        header_row = QHBoxLayout()
        header_row.setSpacing(0)

        title = QLabel("inscribe")
        title.setObjectName("headerTitle")
        header_row.addWidget(title)

        dot = QLabel(".")
        dot.setObjectName("headerAccent")
        header_row.addWidget(dot)

        subtitle = QLabel("  handwriting recognition")
        subtitle.setObjectName("headerSubtitle")
        header_row.addWidget(subtitle)

        header_row.addStretch()

        # ── Camera index selector (spin box + switch button) ─────
        cam_label = QLabel("CAMERA")
        cam_label.setObjectName("selectorLabel")
        header_row.addWidget(cam_label)

        self.camera_spin = QSpinBox()
        self.camera_spin.setMinimum(0)
        self.camera_spin.setMaximum(9)
        self.camera_spin.setFixedWidth(72)
        header_row.addWidget(self.camera_spin)

        self.switch_cam_button = QPushButton("Switch")
        self.switch_cam_button.setFixedWidth(72)
        self.switch_cam_button.clicked.connect(self.switch_camera)
        header_row.addWidget(self.switch_cam_button)

        header_row.addSpacing(16)

        # ── OCR model selector dropdown ──────────────────────────
        model_label = QLabel("MODEL")
        model_label.setObjectName("selectorLabel")
        header_row.addWidget(model_label)

        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "EasyOCR",
            "Hybrid (EasyOCR + TrOCR)",
            "PaddleOCR",
            "Tesseract",
        ])
        self.model_combo.currentIndexChanged.connect(self.on_model_change)
        header_row.addWidget(self.model_combo)

        root.addLayout(header_row)

        # ── Splitter: video (left) | recognized text (right) ───
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(2)

        # ── Left panel — live webcam feed + action buttons ───────
        left_panel = QFrame()
        left_panel.setObjectName("leftPanel")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        feed_label = QLabel("LIVE FEED")
        feed_label.setObjectName("sectionLabel")
        left_layout.addWidget(feed_label)

        self.video_label = QLabel()
        self.video_label.setObjectName("videoLabel")
        self.video_label.setFixedSize(640, 480)
        self.video_label.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.video_label, alignment=Qt.AlignCenter)

        # Action buttons beneath the video feed
        # Snap = capture current frame, Upload = load image from disk
        action_row = QHBoxLayout()
        action_row.setSpacing(8)

        self.snap_button = QPushButton("  Snap Photo")
        self.snap_button.setObjectName("btnSnap")
        self.snap_button.setCursor(Qt.PointingHandCursor)
        self.snap_button.clicked.connect(self.snap_photo)
        action_row.addWidget(self.snap_button)

        self.upload_button = QPushButton("  Upload Image")
        self.upload_button.setObjectName("btnUpload")
        self.upload_button.setCursor(Qt.PointingHandCursor)
        self.upload_button.clicked.connect(self.upload_photo)
        action_row.addWidget(self.upload_button)

        self.start_stop_button = QPushButton("Stop Video")
        self.start_stop_button.setObjectName("btnStartStop")
        self.start_stop_button.setCursor(Qt.PointingHandCursor)
        self.start_stop_button.clicked.connect(self.toggle_video_feed)
        action_row.addWidget(self.start_stop_button)

        action_row.addStretch()

        self.exit_button = QPushButton("Exit")
        self.exit_button.setObjectName("btnExit")
        self.exit_button.setCursor(Qt.PointingHandCursor)
        self.exit_button.clicked.connect(self.close)
        action_row.addWidget(self.exit_button)

        left_layout.addLayout(action_row)
        left_layout.addStretch()

        # ── Right panel — OCR text output ────────────────────────
        right_panel = QFrame()
        right_panel.setObjectName("rightPanel")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        output_label = QLabel("RECOGNIZED TEXT")
        output_label.setObjectName("sectionLabel")
        right_layout.addWidget(output_label)

        self.text_field = QTextEdit()
        self.text_field.setObjectName("outputField")
        self.text_field.setReadOnly(True)
        self.text_field.setPlaceholderText(
            "Point your camera at handwritten text, or upload an image...\n\n"
            "Detected words will appear here with bounding boxes drawn on the video feed."
        )
        right_layout.addWidget(self.text_field)

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 5)  # equal size for both panels
        splitter.setStretchFactor(1, 5)

        root.addWidget(splitter, stretch=1)

        # ── Status Bar ───────────────────────────────────────────
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready - load an image or start webcam")

        # ── Video capture + periodic refresh timer ───────────────
        self.cap = cv2.VideoCapture(0)        # default camera
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_video_feed)

        # Kick off the first model load and start the video loop
        self.load_model(0)
        self.timer.start(100)  # ~10 fps refresh rate

    def on_model_change(self, index):
        """Slot triggered when the user selects a different OCR model from the dropdown."""
        self.load_model(index)

    def load_model(self, index):
        """Lazy-load the OCR back-end for the given combo-box *index*.

        The video timer is paused during loading to avoid processing
        frames without a ready model, and resumed once loading succeeds.
        """
        # Pause the video feed while the (potentially heavy) model loads
        if hasattr(self, 'timer') and self.timer is not None:
            self.timer.stop()
        if hasattr(self, 'status_bar'):
            self.status_bar.showMessage("Loading model... please wait")
        self.text_field.append("Loading Model... Please wait.")
        QApplication.processEvents()  # flush the UI so the user sees the message

        try:
            # EasyOCR is needed by both pure-EasyOCR and Hybrid modes
            if index == 0 or index == 1:
                if self.easyocr_reader is None:
                    import easyocr
                    self.easyocr_reader = easyocr.Reader(['en'])

            # Hybrid mode additionally needs TrOCR for recognition
            if index == 1:
                if self.trocr_model is None:
                    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
                    import torch
                    self.trocr_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                    self.trocr_processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
                    self.trocr_model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten').to(self.trocr_device)

            # PaddleOCR — a single call handles both detection and recognition
            if index == 2:
                if self.paddle_reader is None:
                    from paddleocr import PaddleOCR
                    self.paddle_reader = PaddleOCR(use_textline_orientation=True, lang='en')

            # Tesseract — verify the binary is reachable before accepting
            if index == 3:
                import pytesseract
                if os.path.isfile(_TESSERACT_CMD):
                    pytesseract.pytesseract.tesseract_cmd = _TESSERACT_CMD
                pytesseract.get_tesseract_version()  # raises if tesseract is missing
                self.tesseract_available = True

            self.text_field.clear()
            self.text_field.append(f"Loaded {self.model_combo.currentText()} ready.")
            if hasattr(self, 'status_bar'):
                self.status_bar.showMessage(f"{self.model_combo.currentText()} loaded - ready")
        except Exception as e:
            QMessageBox.warning(self, "Load Error", f"Failed to load model. Ensure dependencies are installed.\n\nError: {e}")
            self.model_combo.setCurrentIndex(0)  # fall back to EasyOCR

        # Resume the video feed if it was running before the load
        if self.video_running and hasattr(self, 'timer') and self.timer is not None:
            self.timer.start(100)

    def recognize_text(self, frame):
        """Run the currently selected OCR engine on *frame* (BGR numpy array).

        Returns the same frame with green bounding boxes and labels
        drawn on top.  Also updates the text output panel on the right.
        """
        index = self.model_combo.currentIndex()
        recognized_text = ""
        results = []  # list of (bbox, text) tuples collected by each engine

        try:
            # ── EasyOCR ──────────────────────────────────────────
            if index == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                raw_results = self.easyocr_reader.readtext(gray)
                for (bbox, text, prob) in raw_results:
                    results.append((bbox, text))

            # ── Hybrid: EasyOCR detects regions, TrOCR recognizes text ──
            elif index == 1:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # Step 1: Use EasyOCR purely as a text-region detector
                raw_results = self.easyocr_reader.readtext(gray)
                for (bbox, text, prob) in raw_results:
                    # Crop each detected region with a small padding margin
                    pts = np.array(bbox, dtype=np.int32)
                    rect = cv2.boundingRect(pts)
                    x, y, w, h = rect
                    pad = 5
                    x = max(0, x - pad)
                    y = max(0, y - pad)
                    w = min(frame.shape[1] - x, w + 2*pad)
                    h = min(frame.shape[0] - y, h + 2*pad)

                    crop = frame[y:y+h, x:x+w]
                    if crop.size == 0: continue

                    # Step 2: Feed the cropped region to TrOCR for recognition
                    pil_image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    pixel_values = self.trocr_processor(pil_image, return_tensors="pt").pixel_values.to(self.trocr_device)
                    generated_ids = self.trocr_model.generate(pixel_values)
                    generated_text = self.trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

                    results.append((bbox, generated_text))

            # ── PaddleOCR — handles detection + recognition in one call ──
            elif index == 2:
                for page in self.paddle_reader.predict(frame):
                    for bbox, text in zip(page['dt_polys'], page['rec_texts']):
                        results.append((bbox.tolist(), text))

            # ── Tesseract — word-level bounding boxes ────────────
            elif index == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                import pytesseract
                if os.path.isfile(_TESSERACT_CMD):
                    pytesseract.pytesseract.tesseract_cmd = _TESSERACT_CMD
                d = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
                n_boxes = len(d['text'])
                for i in range(n_boxes):
                    # Only keep detections with reasonable confidence (> 30%)
                    if int(d['conf'][i]) > 30 and d['text'][i].strip():
                        (x, y, w, h) = (d['left'][i], d['top'][i], d['width'][i], d['height'][i])
                        bbox = [[x, y], [x+w, y], [x+w, y+h], [x, y+h]]
                        results.append((bbox, d['text'][i]))
        except Exception as e:
            print(f"Error in OCR: {e}")

        # ── Draw bounding boxes and text labels on the frame ─────
        for (bbox, text) in results:
            pts = np.array(bbox, dtype=np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.putText(frame, text, (pts[0][0], max(0, pts[0][1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            recognized_text += text + ' '

        # Update the text panel only when there is something to show
        if recognized_text.strip():
            self.text_field.clear()
            self.text_field.append(recognized_text.strip())

        return frame

    def update_video_feed(self):
        """Timer callback: grab a frame, run OCR, and display the annotated result."""
        ret, frame = self.cap.read()
        if ret:
            # Run OCR on a copy so the original frame stays untouched
            frame_with_boxes = self.recognize_text(frame.copy())

            # Convert BGR (OpenCV) -> RGB (Qt) and scale to fit the video label
            frame_with_boxes_rgb = cv2.cvtColor(frame_with_boxes, cv2.COLOR_BGR2RGB)
            h, w, ch = frame_with_boxes_rgb.shape
            bytes_per_line = ch * w
            convert_to_Qt_format = QImage(frame_with_boxes_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
            p = convert_to_Qt_format.scaled(640, 480, Qt.KeepAspectRatio)

            self.video_label.setPixmap(QPixmap.fromImage(p))

    def _process_static_frame(self, frame):
        """Run OCR on a single static frame (snapped photo or uploaded image).

        Pauses the live feed so the annotated result stays on screen.
        """
        if self.video_running:
            self.timer.stop()
            self.video_running = False
            self.start_stop_button.setText("Start Video")
        self.status_bar.showMessage("Processing image...")
        QApplication.processEvents()

        annotated = self.recognize_text(frame.copy())
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.video_label.setPixmap(
            QPixmap.fromImage(qt_img.scaled(640, 480, Qt.KeepAspectRatio))
        )
        self.status_bar.showMessage("Image processed - see recognized text")

    def switch_camera(self):
        """Release the current camera and open the one selected in the spin box."""
        new_index = self.camera_spin.value()
        self.timer.stop()
        self.cap.release()
        self.cap = cv2.VideoCapture(new_index)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "Camera Error", f"Could not open camera {new_index}.")
            self.cap = cv2.VideoCapture(0)  # fall back to default
            self.camera_spin.setValue(0)
        if self.video_running:
            self.timer.start(100)

    def snap_photo(self):
        """Capture a single frame from the live feed and run OCR on it."""
        ret, frame = self.cap.read()
        if ret:
            self._process_static_frame(frame)
        else:
            QMessageBox.warning(self, "Snap Error", "Could not capture a frame from the camera.")

    def upload_photo(self):
        """Open a file dialog for the user to pick an image, then run OCR on it."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.webp)"
        )
        if not path:
            return
        frame = cv2.imread(path)
        if frame is None:
            QMessageBox.warning(self, "Load Error", "Could not read the selected image.")
            return
        self._process_static_frame(frame)

    def toggle_video_feed(self):
        """Start or stop the live webcam feed (toggled by the Start/Stop button)."""
        self.video_running = not self.video_running
        if self.video_running:
            self.timer.start(100)
            self.start_stop_button.setText("Stop Video")
            self.status_bar.showMessage("Live feed running")
        else:
            self.timer.stop()
            self.start_stop_button.setText("Start Video")
            self.status_bar.showMessage("Live feed paused")

    def closeEvent(self, event):
        """Clean up the camera and any OpenCV windows before the app exits."""
        self.cap.release()
        cv2.destroyAllWindows()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = HandwritingRecognitionApp()
    window.show()
    sys.exit(app.exec_())
