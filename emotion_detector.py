
import cv2
import numpy as np
import os
import time

class EmotionDetector:
    def __init__(self):
        # Load pre-trained face detection model
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Emotion labels
        self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
        # Image preprocessing parameters
        self.target_size = (48, 48)
        
    def preprocess_face(self, face_img):
        # Convert to grayscale
        gray_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        
        # Resize to target size
        resized_face = cv2.resize(gray_face, self.target_size)
        
        return resized_face
    
    def detect_emotion(self, frame):
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply histogram equalization to improve contrast
        gray = cv2.equalizeHist(gray)
        
        # Detect faces with improved parameters
        # Reduced scale factor for better detection of different sized faces
        # Increased minNeighbors for fewer false positives
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.05,  # Reduced from 1.1 for better detection
            minNeighbors=6,    # Increased from 4 to reduce false positives
            minSize=(30, 30),  # Minimum face size to detect
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        results = []
        
        # Process each face
        for (x, y, w, h) in faces:
            # Extract face region
            face_roi = frame[y:y+h, x:x+w]
            
            # Skip if face ROI is empty
            if face_roi.size == 0:
                continue
                
            try:
                # Preprocess face for emotion detection
                processed_face = self.preprocess_face(face_roi)
                
                # For demo purposes, we'll use a simple heuristic instead of ML model
                # In a real application, you would use a trained model here
                # This is just a placeholder that assigns random emotions with higher probability for neutral
                rand_val = np.random.random()
                if rand_val > 0.7:
                    emotion_index = np.random.randint(0, 6)  # Random emotion other than neutral
                else:
                    emotion_index = 6  # Neutral
                
                emotion_label = self.emotion_labels[emotion_index]
                confidence = np.random.uniform(0.7, 0.95)  # Random confidence value
                
                # Draw rectangle around face
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # Display emotion label with improved visibility
                label_background = (x, y-25, x + len(emotion_label)*12 + 45, y-5)
                cv2.rectangle(frame, (label_background[0], label_background[1]), 
                             (label_background[2], label_background[3]), (0, 0, 0), -1)
                cv2.putText(frame, f"{emotion_label} ({confidence:.2f})", 
                           (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Save results
                results.append({
                    'timestamp': time.time(),
                    'emotion': emotion_label,
                    'confidence': float(confidence),
                    'face_position': (x, y, w, h)
                })
                
            except Exception as e:
                print(f"Error processing face: {e}")
                continue
        
        return frame, results
    
    def start_webcam(self, save_callback=None):
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return
        
        while True:
            # Read frame
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Failed to capture frame.")
                break
            
            # Detect emotions
            processed_frame, emotion_results = self.detect_emotion(frame)
            
            # Save results to database if callback provided
            if save_callback and emotion_results:
                save_callback(emotion_results)
            
            # Display frame
            cv2.imshow('Facial Expression Detection', processed_frame)
            
            # Break loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()