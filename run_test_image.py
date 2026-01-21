import cv2
import json
import os

import numpy as np

from core.pipeline import Pipeline
from core.tts import Speaker
from llm.openai_client import LLMClient
from config import OPENAI_API_KEY, SYSTEM_PROMPT

# Perception modules
from perception.ocr_reader import OCRReader
from perception.object_detection_yolo import YoloObjectDetector
from perception.face_recognition_dlib import FaceRecognizer
from perception.emotion_recognition import EmotionRecognizer

def load_known_faces():
    folder = "known_faces"
    known = []

    for fname in os.listdir(folder):
        if fname.endswith(".npy"):
            name = fname.replace(".npy", "")
            encoding = np.load(os.path.join(folder, fname))
            known.append({"name": name, "encoding": encoding})

    return known

def run_on_image(image_path):
    print(f"\n🔍 Processing image: {image_path}")
    frame = cv2.imread(image_path)
    if frame is None:
        print("❌ Error: Could not load image.")
        return

    # Initialize perception modules
    known_faces = load_known_faces()
    face_recognizer = FaceRecognizer(known_faces)
    emotion_recognizer = EmotionRecognizer(model=None)  # Plug in your model
    ocr_reader = OCRReader()
    object_detector = YoloObjectDetector()

    pipeline = Pipeline(
        face_recognizer,
        emotion_recognizer,
        ocr_reader,
        object_detector
    )

    # Run perception
    scene_json = pipeline.process_frame(frame)
    print("\n📦 Perception Output:")
    print(json.dumps(scene_json, indent=2))

    # Run LLM reasoning
    llm = LLMClient(OPENAI_API_KEY, SYSTEM_PROMPT)
    llm_response = llm.get_priority_response(scene_json)

    print("\n🧠 LLM Output:")
    print(json.dumps(llm_response, indent=2))

    # Speak result
    speaker = Speaker()
    speaker.speak(llm_response.get("final_spoken_message", ""))

if __name__ == "__main__":
    # Single PNG test
    image_path = "test_images/sample.png"
    print("from test_image.py --- before call run_on_image")
    run_on_image(image_path)
