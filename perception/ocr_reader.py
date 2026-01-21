import pytesseract
import cv2

class OCRReader:
    def __init__(self, lang="eng"):
        self.lang = lang

    def read_text(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray, lang=self.lang)
        text = text.strip()
        if not text:
            return []
        return [{
            "id": "txt_1",
            "content": text,
            "bbox": None  # can be extended with text detection
        }]
