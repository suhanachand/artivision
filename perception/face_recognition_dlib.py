import face_recognition
import numpy as np

class FaceRecognizer:
    def __init__(self, known_faces):
        # known_faces: list of dicts { "name": str, "encoding": np.array }
        self.known_faces = known_faces

    def detect_and_recognize(self, frame):
        #rgbcd = frame[:, :, ::-1]
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        locations = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, locations)

        faces = []
        for (top, right, bottom, left), encoding in zip(locations, encodings):
            name = "Unknown"
            # simple nearest neighbor
            best_match_name = None
            best_distance = 0.6
            for kf in self.known_faces:
                dist = face_recognition.face_distance([kf["encoding"]], encoding)[0]
                if dist < best_distance:
                    best_distance = dist
                    best_match_name = kf["name"]
            if best_match_name:
                name = best_match_name

            faces.append({
                "id": f"face_{len(faces)+1}",
                "name": name,
                "confidence": float(1 - best_distance),
                "emotion": None,  # filled by emotion module
                "bbox": [left, top, right, bottom]
            })
        return faces
