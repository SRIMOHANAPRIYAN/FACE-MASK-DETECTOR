import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuration
MODEL_PATH = "./mask_detector_model.h5"
FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
IMG_SIZE = 224

class ImageMaskDetector:
    def __init__(self, model_path, face_cascade_path):
        """Initialize the image detector"""
        print("="*60)
        print("FACE MASK DETECTOR - IMAGE PREDICTION")
        print("="*60)
        
        print("\n[1] Loading face cascade classifier...")
        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
        
        print("[2] Loading trained mask detection model...")
        try:
            self.model = load_model(model_path)
            print(f"✓ Model loaded successfully")
        except FileNotFoundError:
            print(f"✗ Error: Model not found at {model_path}")
            raise
        
        self.class_names = ['WITH MASK', 'WITHOUT MASK']
        self.colors = {0: (0, 255, 0), 1: (0, 0, 255)}
        print("\n✓ Detector initialized!\n")
    
    def preprocess_face(self, face_roi):
        """Preprocess face region"""
        face_resized = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
        face_array = image.img_to_array(face_resized)
        face_array = np.expand_dims(face_array, axis=0)
        face_array = face_array / 255.0
        return face_array
    
    def predict_mask(self, face_roi):
        """Predict mask status"""
        face_array = self.preprocess_face(face_roi)
        prediction = self.model.predict(face_array, verbose=0)
        class_idx = np.argmax(prediction[0])
        confidence = prediction[0][class_idx]
        return class_idx, confidence
    
    def draw_detection(self, frame, x, y, w, h, class_idx, confidence):
        """Draw bounding box and label"""
        color = self.colors[class_idx]
        label = self.class_names[class_idx]
        text = f"{label} ({confidence:.2f})"
        
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        (text_width, text_height) = cv2.getTextSize(text, font, font_scale, thickness)[0]
        
        text_offset_x = x
        text_offset_y = y - 10
        
        cv2.rectangle(
            frame,
            (text_offset_x, text_offset_y - text_height - 5),
            (text_offset_x + text_width + 5, text_offset_y + 5),
            color, -1
        )
        
        text_color = (255, 255, 255) if class_idx == 1 else (0, 0, 0)
        cv2.putText(frame, text, (text_offset_x + 2, text_offset_y - 5),
                   font, font_scale, text_color, thickness)
        
        return frame
    
    def predict_image(self, image_path):
        """Detect masks in a single image"""
        print(f"\n[*] Processing: {image_path}")
        
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            print(f"✗ Error: Could not read image")
            return None
        
        original = img.copy()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        
        if len(faces) == 0:
            print("⚠ No faces detected in image")
            return original
        
        print(f"✓ Detected {len(faces)} face(s)")
        
        # Process each face
        for (x, y, w, h) in faces:
            face_roi = img[y:y+h, x:x+w]
            class_idx, confidence = self.predict_mask(face_roi)
            img = self.draw_detection(img, x, y, w, h, class_idx, confidence)
            
            status = "MASK DETECTED" if class_idx == 0 else "NO MASK"
            print(f"  → {status} (confidence: {confidence:.2f})")
        
        return img
    
    def predict_batch(self, image_dir, output_dir=None):
        """Detect masks in multiple images"""
        image_dir = Path(image_dir)
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True)
        
        image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))
        
        print(f"\n[*] Processing {len(image_files)} image(s) from {image_dir}\n")
        
        for image_path in image_files:
            result = self.predict_image(str(image_path))
            
            if result is not None and output_dir:
                output_path = output_dir / f"detected_{image_path.name}"
                cv2.imwrite(str(output_path), result)
                print(f"✓ Saved: {output_path}\n")

if __name__ == "__main__":
    detector = ImageMaskDetector(MODEL_PATH, FACE_CASCADE_PATH)
    
    # Example usage:
    # 1. Single image prediction
    result = detector.predict_image('./test_image.jpg')
    if result is not None:
        cv2.imshow('Detection Result', result)
        cv2.imwrite('result.jpg', result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()