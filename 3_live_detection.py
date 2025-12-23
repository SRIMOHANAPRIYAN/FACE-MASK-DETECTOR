import cv2
import numpy as np
import tensorflow as tf
from keras.models import load_model
from keras.preprocessing.image import img_to_array
import warnings
warnings.filterwarnings('ignore')

# Configuration
MODEL_PATH = "./mask_detector_model.h5"
FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.7

class MaskDetector:
    def __init__(self, model_path, face_cascade_path):
        """Initialize the mask detector"""
        print("="*60)
        print("FACE MASK DETECTOR - LIVE VIDEO")
        print("="*60)
        
        print("\n[1] Loading face cascade classifier...")
        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
        
        print("[2] Loading trained mask detection model...")
        try:
            self.model = load_model(model_path)
            print(f"✓ Model loaded successfully from {model_path}")
        except FileNotFoundError:
            print(f"✗ Error: Model not found at {model_path}")
            print("   Please train the model first using 2_train_model.py")
            raise
        
        self.class_labels = {0: 'without_mask', 1: 'with_mask'}
        self.class_names = ['WITHOUT MASK', 'WITH MASK']
        self.colors = {0: (0,0,255), 1: (0, 255, 0)}  # Green for no mask, Red for mask
        
        print("\n✓ Model and cascade classifier initialized!")
        print("\nPress 'q' to quit | 's' to save frame")
        print("="*60 + "\n")
    
    def preprocess_face(self, face_roi):
        """Preprocess face region for model prediction"""
        # Resize to model input size
        face_resized = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
        
        # Normalize pixel values
        face_array = img_to_array(face_resized)
        face_array = np.expand_dims(face_array, axis=0)
        face_array = face_array / 255.0
        
        return face_array
    
    def predict_mask(self, face_roi):
        """Predict if face has mask or not"""
        # Preprocess face
        face_array = self.preprocess_face(face_roi)
        
        # Predict
        prediction = self.model.predict(face_array, verbose=0)
        class_idx = np.argmax(prediction[0])
        confidence = prediction[0][class_idx]
        
        return class_idx, confidence
    
    def draw_detection(self, frame, x, y, w, h, class_idx, confidence):
        """Draw bounding box and label on frame"""
        # Determine color and label
        color = self.colors[class_idx]
        label = self.class_names[class_idx]
        
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
        
        # Prepare text
        text = f"{label} ({confidence:.2f})"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        
        # Get text size for background
        (text_width, text_height) = cv2.getTextSize(text, font, font_scale, thickness)[0]
        
        # Draw background rectangle for text
        bg_color = color
        text_offset_x = x
        text_offset_y = y - 10
        
        cv2.rectangle(
            frame,
            (text_offset_x, text_offset_y - text_height - 5),
            (text_offset_x + text_width + 5, text_offset_y + 5),
            bg_color,
            -1
        )
        
        # Put text
        text_color = (255, 255, 255) if class_idx == 1 else (0, 0, 0)  # White text for red box, black for green
        cv2.putText(
            frame,
            text,
            (text_offset_x + 2, text_offset_y - 5),
            font,
            font_scale,
            text_color,
            thickness
        )
        
        return frame
    
    def run(self):
        """Run live detection"""
        print("\n[3] Starting webcam...")
        
        # Open webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("✗ Error: Unable to open webcam")
            return
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"✓ Webcam opened: {width}x{height} @ {fps} FPS\n")
        
        # Video writer for saving
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = None
        recording = False
        frame_count = 0
        
        print("Starting live detection...\n")
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    print("✗ Error reading frame")
                    break
                
                frame_count += 1
                
                # Flip frame for selfie-like view
                frame = cv2.flip(frame, 1)
                
                # Convert to grayscale for face detection
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Detect faces
                faces = self.face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(30, 30),
                    flags=cv2.CASCADE_SCALE_IMAGE
                )
                
                # Process each detected face
                for (x, y, w, h) in faces:
                    # Extract face region
                    face_roi = frame[y:y+h, x:x+w]
                    
                    # Predict
                    class_idx, confidence = self.predict_mask(face_roi)
                    
                    # Skip if confidence is too low
                    if confidence < CONFIDENCE_THRESHOLD:
                        continue
                    
                    # Draw detection
                    frame = self.draw_detection(frame, x, y, w, h, class_idx, confidence)
                
                # Display frame info
                cv2.putText(
                    frame,
                    f"Faces Detected: {len(faces)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
                )
                cv2.putText(
                    frame,
                    f"Frame: {frame_count}", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
                )
                
                # Show frame
                cv2.imshow('Face Mask Detector', frame)
                
                # Key handling
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):  # Quit
                    print("\n✓ Exiting...")
                    break
                
                elif key == ord('s'):  # Save frame
                    filename = f'detection_{frame_count}.jpg'
                    cv2.imwrite(filename, frame)
                    print(f"✓ Frame saved: {filename}")
                
                elif key == ord('r'):  # Start/Stop recording
                    if not recording:
                        out = cv2.VideoWriter(
                            'mask_detection_video.mp4', fourcc, fps, (width, height)
                        )
                        recording = True
                        print("✓ Recording started...")
                    else:
                        out.release()
                        recording = False
                        print("✓ Recording stopped")
                
                # Write frame if recording
                if recording and out is not None:
                    out.write(frame)
        
        except KeyboardInterrupt:
            print("\n✓ Interrupted by user")
        
        finally:
            # Release resources
            cap.release()
            if recording and out is not None:
                out.release()
            cv2.destroyAllWindows()
            print("✓ Resources released")
            print("="*60)

if __name__ == "__main__":
    detector = MaskDetector(MODEL_PATH, FACE_CASCADE_PATH)
    detector.run()