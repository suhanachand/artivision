from perception.ocr_reader import OCRReader
from perception.object_detection_yolo import YoloObjectDetector
from perception.face_recognition_dlib import FaceRecognizer
from perception.emotion_recognition import EmotionRecognizer

class Pipeline:
    def __init__(self, face_recognizer, emotion_recognizer, ocr_reader, object_detector):
        self.face_recognizer = face_recognizer
        self.emotion_recognizer = emotion_recognizer
        self.ocr_reader = ocr_reader
        self.object_detector = object_detector

    def process_frame(self, frame):
        faces = self.face_recognizer.detect_and_recognize(frame)
        objects = self.object_detector.detect(frame)
        texts = self.ocr_reader.read_text(frame)

        # fill emotions
        # (crop faces and call emotion_recognizer.predict_emotion)
        # omitted for brevity

        scene = {
            "detections": {
                "faces": faces,
                "objects": objects,
                "texts": texts
            }
        }
        return scene
