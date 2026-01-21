class EmotionRecognizer:
    def __init__(self, model):
        self.model = model  # load your FER model here

    def predict_emotion(self, face_image):
        # TODO: implement model inference
        # return one of: "happy", "sad", "angry", "neutral", etc.
        return "neutral"
