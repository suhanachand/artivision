from core.camera import Camera
from core.pipeline import Pipeline
from core.tts import Speaker
from llm.openai_client import LLMClient
from config import OPENAI_API_KEY, SYSTEM_PROMPT

def main():
    cam = Camera(0)
    speaker = Speaker()
    llm = LLMClient(OPENAI_API_KEY, SYSTEM_PROMPT)

    # TODO: load known faces, emotion model, etc.
    face_recognizer = ...
    emotion_recognizer = ...
    ocr_reader = ...
    object_detector = ...

    pipeline = Pipeline(face_recognizer, emotion_recognizer, ocr_reader, object_detector)

    while True:
        frame = cam.get_frame()
        if frame is None:
            break

        scene_json = pipeline.process_frame(frame)
        llm_response = llm.get_priority_response(scene_json)

        message = llm_response.get("final_spoken_message", "")
        speaker.speak(message)

        # add a keypress break if you want
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break

    cam.release()

if __name__ == "__main__":
    main()
