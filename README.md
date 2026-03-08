# Point and Read 2

Welcome to Point and Read 2! This is a desktop application designed for real-time handwriting recognition. By pointing your webcam at handwritten text, the app detects and transcribes it on your screen. You can also take a photo or upload an image for transcription.

The application supports multiple OCR (Optical Character Recognition) backends:
- EasyOCR
- Hybrid (EasyOCR for detection and TrOCR for recognition)
- PaddleOCR
- Tesseract

It is built using PyQt5 and OpenCV.

## Project Structure

- `app.py`: The complete application featuring multiple OCR engines, camera switching, image upload, and photo capture capabilities.
- `main.py`: A simpler version of the application that uses only EasyOCR.
- `requirements.txt`: The list of Python dependencies required to run the application.

## Getting Started

To run this application, you will need Python 3.9 or a newer version installed on your computer.

1. First, clone the repository to your local machine:

```bash
git clone https://github.com/AmanSinghNp/point-and-read-2.git
cd point-and-read-2
```

2. Next, create a virtual environment and activate it. This helps keep the project dependencies separate from your main system:

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install the required dependencies using pip:

```bash
pip install -r requirements.txt
```

4. (Optional) If you want to use the Tesseract engine, you must install Tesseract OCR separately. You can find instructions for Windows here: https://github.com/UB-Mannheim/tesseract/wiki

## How to Use the App

To run the full-featured application, use the following command:

```bash
python app.py
```

If you prefer to run the simple version, use this command:

```bash
python main.py
```

Once the application opens, you will see your webcam feed. As you show handwritten text to the camera, the detected text will be highlighted with bounding boxes and displayed in the side panel. You can easily switch between different OCR engines using the model dropdown menu.

## License

This project is licensed under the MIT License.
