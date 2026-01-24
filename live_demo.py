# -*- coding: utf-8 -*-
"""
Live Hand Gesture Detection using Webcam
Real-time gesture phase detection with MediaPipe hand tracking
"""

import numpy as np
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import cv2
import mediapipe as mp
import tensorflow as tf
from collections import deque

# Gesture phase labels
PHASE_LABELS = {
    0: "REST (D)",
    1: "PREPARATION (P)", 
    2: "STROKE (S)",
    3: "HOLD (H)",
    4: "RETRACTION (R)"
}

PHASE_COLORS = {
    0: (128, 128, 128),  # Gray
    1: (0, 255, 255),    # Yellow (BGR)
    2: (0, 255, 0),      # Green
    3: (255, 0, 0),      # Blue
    4: (0, 0, 255),      # Red
}

class LiveGestureDetector:
    def __init__(self, model_path=None, seq_len=32):
        self.seq_len = seq_len
        self.feature_buffer = deque(maxlen=seq_len)
        
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Build model
        self.model = self._build_model()
        
        # Load weights if available
        if model_path and os.path.exists(model_path):
            print(f"Loading model weights from {model_path}")
            try:
                self.model.load_weights(model_path)
                print("Weights loaded successfully!")
            except Exception as e:
                print(f"Could not load weights: {e}")
                print("Using untrained model...")
        
        # For normalization (approximate values)
        self.mean = np.zeros(32)
        self.std = np.ones(32)
        
    def _build_model(self):
        """Build LSTM model for gesture classification"""
        inputs = tf.keras.Input(shape=(self.seq_len, 32))
        x = tf.keras.layers.LSTM(32, return_sequences=True)(inputs)
        outputs = tf.keras.layers.Dense(5, activation='softmax')(x)
        model = tf.keras.Model(inputs, outputs)
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
        return model
    
    def extract_features(self, frame, results):
        """Extract 32 features from hand landmarks"""
        features = np.zeros(32)
        
        if results.multi_hand_landmarks:
            for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks[:2]):
                # Get 21 landmarks per hand, use x, y positions
                # We'll use 16 features per hand (8 key landmarks * 2 coords)
                key_points = [0, 4, 5, 8, 9, 12, 13, 16]  # Wrist, thumb tip, index base, index tip, etc.
                
                for i, point_idx in enumerate(key_points):
                    landmark = hand_landmarks.landmark[point_idx]
                    base_idx = hand_idx * 16 + i * 2
                    if base_idx + 1 < 32:
                        features[base_idx] = landmark.x
                        features[base_idx + 1] = landmark.y
        
        return features
    
    def predict(self, features):
        """Make prediction on sequence of features"""
        self.feature_buffer.append(features)
        
        if len(self.feature_buffer) < self.seq_len:
            return None, None
        
        # Prepare input
        seq = np.array(self.feature_buffer)
        seq = (seq - self.mean) / (self.std + 1e-8)
        seq = seq.reshape(1, self.seq_len, 32)
        
        # Predict
        pred = self.model.predict(seq, verbose=0)
        pred_class = np.argmax(pred[0, -1])  # Last timestep prediction
        confidence = pred[0, -1, pred_class]
        
        return pred_class, confidence
    
    def draw_info(self, frame, pred_class, confidence, fps):
        """Draw prediction info on frame"""
        h, w = frame.shape[:2]
        
        # Draw background panel
        cv2.rectangle(frame, (10, 10), (350, 150), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (350, 150), (255, 255, 255), 2)
        
        # Title
        cv2.putText(frame, "GESTURE DETECTION", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (250, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Buffer status
        buffer_pct = len(self.feature_buffer) / self.seq_len * 100
        cv2.putText(frame, f"Buffer: {buffer_pct:.0f}%", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Draw buffer bar
        bar_width = int(200 * len(self.feature_buffer) / self.seq_len)
        cv2.rectangle(frame, (120, 58), (320, 75), (100, 100, 100), -1)
        cv2.rectangle(frame, (120, 58), (120 + bar_width, 75), (0, 255, 0), -1)
        
        if pred_class is not None:
            # Prediction
            label = PHASE_LABELS[pred_class]
            color = PHASE_COLORS[pred_class]
            
            cv2.putText(frame, f"Phase: {label}", (20, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Confidence: {confidence*100:.1f}%", (20, 135),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            # Draw confidence bar
            conf_width = int(200 * confidence)
            cv2.rectangle(frame, (150, 123), (350, 140), (100, 100, 100), -1)
            cv2.rectangle(frame, (150, 123), (150 + conf_width, 140), color, -1)
        else:
            cv2.putText(frame, "Collecting data...", (20, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Instructions at bottom
        cv2.putText(frame, "Press 'Q' to quit | 'R' to reset buffer", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def run(self):
        """Main loop for live detection"""
        print("\n" + "="*50)
        print("  LIVE HAND GESTURE DETECTION")
        print("="*50)
        print("\nStarting webcam...")
        print("Controls:")
        print("  Q - Quit")
        print("  R - Reset buffer")
        print("  S - Screenshot")
        print("\nShow your hands to the camera!")
        print("-"*50)
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("ERROR: Could not open webcam!")
            print("Make sure your webcam is connected and not used by another app.")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        fps = 0
        prev_time = cv2.getTickCount()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame")
                    break
                
                # Flip horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Convert to RGB for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands.process(rgb_frame)
                
                # Draw hand landmarks
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        self.mp_draw.draw_landmarks(
                            frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                            self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                            self.mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2)
                        )
                
                # Extract features and predict
                features = self.extract_features(frame, results)
                pred_class, confidence = self.predict(features)
                
                # Calculate FPS
                curr_time = cv2.getTickCount()
                fps = cv2.getTickFrequency() / (curr_time - prev_time)
                prev_time = curr_time
                
                # Draw info overlay
                frame = self.draw_info(frame, pred_class, confidence, fps)
                
                # Show frame
                cv2.imshow("Live Gesture Detection", frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == ord('Q'):
                    print("\nQuitting...")
                    break
                elif key == ord('r') or key == ord('R'):
                    self.feature_buffer.clear()
                    print("Buffer reset!")
                elif key == ord('s') or key == ord('S'):
                    cv2.imwrite("screenshot.png", frame)
                    print("Screenshot saved!")
                    
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.hands.close()
            print("Camera released. Goodbye!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Live Hand Gesture Detection")
    parser.add_argument('--model', default="lstm", help="Model type")
    parser.add_argument('--size', default=32, type=int, help="Model size")
    args = parser.parse_args()
    
    # Model weights path
    weights_path = f"results/gesture/{args.model}_{args.size}_best.weights.h5"
    
    # Create detector and run
    detector = LiveGestureDetector(model_path=weights_path)
    detector.run()
