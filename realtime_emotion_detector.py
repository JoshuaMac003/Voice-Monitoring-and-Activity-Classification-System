"""
Real-time Face Emotion Detection System
Detects faces from webcam and identifies emotions in real-time.
"""

import cv2
import numpy as np
from deepface import DeepFace
import time
from typing import Dict, List, Tuple, Optional

# Optional: import for voice feedback
try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False


class EmotionDetector:
    """Real-time emotion detection system using webcam."""
    
    def __init__(self, enable_voice: bool = False):
        """
        Initialize the emotion detector.
        
        Args:
            enable_voice: If True, enables text-to-speech feedback
        """
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Error: Could not open webcam")
        
        # Set camera resolution for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Voice feedback (optional)
        self.enable_voice = enable_voice and TTS_AVAILABLE
        if self.enable_voice:
            try:
                self.tts_engine = pyttsx3.init()
                self.tts_engine.setProperty('rate', 150)
            except Exception as e:
                print(f"Warning: Could not initialize TTS: {e}")
                self.enable_voice = False
        
        # Emotion to feedback message mapping
        self.emotion_messages = {
            'happy': "You look cheerful today! 😊",
            'sad': "Feeling down? Remember brighter days ahead 💫",
            'angry': "Looks like you're upset, try taking a deep breath 😤",
            'surprise': "Surprised? Hope it's good news! 😲",
            'neutral': "All calm and composed 😌",
            'fear': "Feeling anxious? Take a moment to breathe 😰",
            'disgust': "Something not sitting well? 😒"
        }
        
        # Track last feedback time to avoid spam
        self.last_feedback_time = {}
        self.feedback_cooldown = 3.0  # seconds between feedback messages
        
        print("✓ Emotion Detection System initialized")
        print("Press 'q' to quit")
        print("-" * 50)
    
    def get_emotion_feedback(self, emotion: str) -> str:
        """Get feedback message for detected emotion."""
        return self.emotion_messages.get(emotion.lower(), f"Detected: {emotion}")
    
    def provide_feedback(self, face_id: int, emotion: str, confidence: float):
        """
        Print feedback message in terminal.
        
        Args:
            face_id: Unique identifier for the face
            emotion: Detected emotion
            confidence: Confidence score (0-1)
        """
        current_time = time.time()
        last_time = self.last_feedback_time.get(face_id, 0)
        
        # Only provide feedback if enough time has passed
        if current_time - last_time >= self.feedback_cooldown:
            message = self.get_emotion_feedback(emotion)
            print(f"[Face {face_id}] {emotion.upper()} ({confidence:.1%}): {message}")
            self.last_feedback_time[face_id] = current_time
            
            # Optional voice feedback
            if self.enable_voice:
                try:
                    self.tts_engine.say(message)
                    self.tts_engine.runAndWait()
                except Exception as e:
                    print(f"TTS Error: {e}")
    
    def detect_emotions(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect faces and emotions in a frame.
        
        Args:
            frame: Input frame from webcam
            
        Returns:
            List of dictionaries containing face info (bbox, emotion, confidence)
        """
        results = []
        
        try:
            # Use DeepFace to analyze emotions
            # enforce_detection=False allows it to work even if faces are partially detected
            analysis = DeepFace.analyze(
                frame,
                actions=['emotion'],
                enforce_detection=False,
                silent=True
            )
            
            # DeepFace can return a single dict or list of dicts
            if isinstance(analysis, list):
                analyses = analysis
            else:
                analyses = [analysis]
            
            for idx, result in enumerate(analyses):
                if 'region' in result and 'emotion' in result:
                    # Extract bounding box
                    region = result['region']
                    x = region['x']
                    y = region['y']
                    w = region['w']
                    h = region['h']
                    
                    # Extract dominant emotion
                    emotions = result['emotion']
                    dominant_emotion = max(emotions, key=emotions.get)
                    confidence = emotions[dominant_emotion] / 100.0  # Convert to 0-1 range
                    
                    results.append({
                        'bbox': (x, y, w, h),
                        'emotion': dominant_emotion,
                        'confidence': confidence,
                        'face_id': idx
                    })
        
        except Exception as e:
            # Silently handle detection errors (e.g., no face detected)
            pass
        
        return results
    
    def draw_results(self, frame: np.ndarray, results: List[Dict]) -> np.ndarray:
        """
        Draw bounding boxes and labels on the frame.
        
        Args:
            frame: Input frame
            results: List of detection results
            
        Returns:
            Annotated frame
        """
        annotated_frame = frame.copy()
        
        for result in results:
            x, y, w, h = result['bbox']
            emotion = result['emotion']
            confidence = result['confidence']
            face_id = result['face_id']
            
            # Draw bounding box
            color = (0, 255, 0)  # Green
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), color, 2)
            
            # Prepare label text
            label = f"{emotion.upper()} ({confidence:.1%})"
            
            # Get text size for background
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            (text_width, text_height), baseline = cv2.getTextSize(
                label, font, font_scale, thickness
            )
            
            # Draw background rectangle for text
            cv2.rectangle(
                annotated_frame,
                (x, y - text_height - baseline - 10),
                (x + text_width, y),
                color,
                -1
            )
            
            # Draw text
            cv2.putText(
                annotated_frame,
                label,
                (x, y - baseline - 5),
                font,
                font_scale,
                (0, 0, 0),  # Black text
                thickness
            )
            
            # Face ID label
            cv2.putText(
                annotated_frame,
                f"Face {face_id}",
                (x, y + h + 20),
                font,
                0.5,
                (255, 255, 255),
                1
            )
        
        return annotated_frame
    
    def run(self):
        """Main loop for real-time emotion detection."""
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Error: Failed to read frame from webcam")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Detect emotions (every frame, but you can skip frames for better performance)
                if frame_count % 2 == 0:  # Process every 2nd frame for better FPS
                    results = self.detect_emotions(frame)
                    
                    # Provide feedback for each detected face
                    for result in results:
                        self.provide_feedback(
                            result['face_id'],
                            result['emotion'],
                            result['confidence']
                        )
                    
                    # Draw results on frame
                    frame = self.draw_results(frame, results)
                
                # Calculate and display FPS
                frame_count += 1
                elapsed_time = time.time() - start_time
                if elapsed_time > 0:
                    fps = frame_count / elapsed_time
                    cv2.putText(
                        frame,
                        f"FPS: {fps:.1f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )
                
                # Display the frame
                cv2.imshow('Real-time Emotion Detection', frame)
                
                # Break loop on 'q' press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources."""
        print("\nCleaning up...")
        self.cap.release()
        cv2.destroyAllWindows()
        print("✓ Resources released")


def main():
    """Entry point for the application."""
    print("=" * 50)
    print("Real-time Face Emotion Detection System")
    print("=" * 50)
    
    try:
        # Initialize detector (set enable_voice=True for voice feedback)
        detector = EmotionDetector(enable_voice=False)
        
        # Run the detection loop
        detector.run()
    
    except Exception as e:
        print(f"Error: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure your webcam is connected and not in use by another app")
        print("2. Install all dependencies: pip install -r requirements.txt")
        print("3. DeepFace will download models on first run - ensure internet connection")


if __name__ == "__main__":
    main()

