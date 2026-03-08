"""Quick smoke test for Tesseract and PaddleOCR."""
import os, sys, warnings
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
warnings.filterwarnings('ignore')

# Test Tesseract
import pytesseract
tess_cmd = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Programs', 'Tesseract-OCR', 'tesseract.exe')
pytesseract.pytesseract.tesseract_cmd = tess_cmd
print(f'Tesseract {pytesseract.get_tesseract_version()} OK at {tess_cmd}')

# Test PaddleOCR v3
import numpy as np, cv2
from paddleocr import PaddleOCR
p = PaddleOCR(use_textline_orientation=True, lang='en')
img = np.zeros((100, 300, 3), dtype=np.uint8)
img[:] = 255
cv2.putText(img, 'Test', (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)
for page in p.predict(img):
    for bbox, text in zip(page['dt_polys'], page['rec_texts']):
        print(f'PaddleOCR detected: "{text}" at {bbox.tolist()}')
print('PaddleOCR OK')
