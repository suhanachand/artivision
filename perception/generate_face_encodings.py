import os
import cv2
import numpy as np
import face_recognition

class FaceEncoder:
    """
    Loads an image, detects the face, generates a 128‑D encoding,
    and saves it as a .npy file inside a folder.
    """

    def __init__(self, save_dir="known_faces"):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    def encode_and_save(self, image_path, person_name):
        """
        image_path: path to PNG/JPG image
        person_name: name to save encoding under (e.g., 'Amit')
        """
        print(f"\n🔍 Loading image: {image_path}")
        image = cv2.imread(image_path)

        if image is None:
            print("❌ Error: Could not load image.")
            return False

        # Convert BGR → RGB for face_recognition
        #rgb = image[:, :, ::-1]
        rgb = np.ascontiguousarray(image[:, :, ::-1])

        # Detect face locations
        boxes = face_recognition.face_locations(rgb)
        if not boxes or len(boxes) == 0:
           print("❌ No face locations detected.")
           return False
        
        # Validate each box before passing to face_encodings
        valid_boxes = []
        for (top, right, bottom, left) in boxes:
            if top < 0 or left < 0 or bottom <= top or right <= left:
               print("⚠️ Invalid bounding box detected, skipping:", (top, right, bottom, left))
               continue
            valid_boxes.append((top, right, bottom, left))

        if len(valid_boxes) == 0:
           print("❌ All detected boxes were invalid.")
           return False

        print("rgb:",rgb)
        print("valid_boxes:",valid_boxes)

        # Now call face_encodings safely
        encodings = face_recognition.face_encodings(rgb, valid_boxes)

        if len(encodings) == 0:
           print("⚠️ Landmarks could not be extracted. Try a clearer, frontal image.")
           return False

        encoding = encodings[0]

        # Save encoding
        save_path = os.path.join(self.save_dir, f"{person_name}.npy")
        np.save(save_path, encoding)

        print(f"✅ Saved encoding for '{person_name}' → {save_path}")
        return True


if __name__ == "__main__":
    encoder = FaceEncoder(save_dir="known_faces")

    # Example usage:
    image_path = "faces/amit.png"   # your PNG file
    person_name = "Amit"

    encoder.encode_and_save(image_path, person_name)
