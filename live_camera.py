# -*- coding: utf-8 -*-
"""
Live Hand Gesture Detection using Webcam
Real-time gesture phase detection using skin color detection
"""

import numpy as np
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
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
    1: (0, 255, 255),    # Yellow
    2: (0, 255, 0),      # Green
    3: (255, 0, 0),      # Blue
    4: (0, 0, 255),      # Red
}


class LiveGestureDetector:
    def __init__(self, model_path=None, seq_len=32):
        self.seq_len = seq_len
        self.feature_buffer = deque(maxlen=seq_len)
        self.prev_contours = []
        
        # Build model
        print("Building model...")
        self.model = self._build_model()
        
        # Load weights if available
        if model_path and os.path.exists(model_path):
            print(f"Loading weights from {model_path}")
            try:
                self.model.load_weights(model_path)
                print("Weights loaded!")
            except Exception as e:
                print(f"Warning: {e}")
        
    def _build_model(self):
        inputs = tf.keras.Input(shape=(self.seq_len, 32))
        x = tf.keras.layers.LSTM(32, return_sequences=True)(inputs)
        outputs = tf.keras.layers.Dense(5, activation='softmax')(x)
        model = tf.keras.Model(inputs, outputs)
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
        return model
    
    def detect_hands(self, frame):
        """Detect hands using skin color"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Skin color range
        lower = np.array([0, 20, 70], dtype=np.uint8)
        upper = np.array([20, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        
        # Clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.erode(mask, kernel, iterations=2)
        mask = cv2.dilate(mask, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Keep large contours (hands)
        hands = [c for c in contours if cv2.contourArea(c) > 5000]
        hands = sorted(hands, key=cv2.contourArea, reverse=True)[:2]
        
        return hands, mask
    
    def extract_features(self, frame, contours):
        """Extract features from hands"""
        features = np.zeros(32)
        h, w = frame.shape[:2]
        
        for i, cnt in enumerate(contours[:2]):
            x, y, bw, bh = cv2.boundingRect(cnt)
            M = cv2.moments(cnt)
            
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = x + bw//2, y + bh//2
            
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            cnt_area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)
            
            base = i * 16
            features[base:base+16] = [
                cx/w, cy/h, x/w, y/h, (x+bw)/w, (y+bh)/h,
                bw/w, bh/h, cnt_area/(w*h), hull_area/(w*h) if hull_area > 0 else 0,
                cnt_area/hull_area if hull_area > 0 else 0,
                bw/bh if bh > 0 else 0,
                perimeter/(2*(w+h)),
                4*np.pi*cnt_area/(perimeter**2) if perimeter > 0 else 0,
                0, 0  # Motion placeholder
            ]
            
            # Add motion
            if self.prev_contours and i < len(self.prev_contours):
                prev_M = cv2.moments(self.prev_contours[i])
                if prev_M["m00"] > 0:
                    features[base+14] = (cx - int(prev_M["m10"]/prev_M["m00"])) / w
                    features[base+15] = (cy - int(prev_M["m01"]/prev_M["m00"])) / h
        
        self.prev_contours = contours
        return features
    
    def predict(self, features):
        self.feature_buffer.append(features)
        
        if len(self.feature_buffer) < self.seq_len:
            return None, None
        
        seq = np.array(self.feature_buffer).reshape(1, self.seq_len, 32)
        pred = self.model.predict(seq, verbose=0)
        pred_class = np.argmax(pred[0, -1])
        confidence = float(pred[0, -1, pred_class])
        
        return pred_class, confidence
    
    def draw_overlay(self, frame, hands, pred_class, confidence, fps):
        h, w = frame.shape[:2]
        
        # Draw hand contours
        for cnt in hands:
            cv2.drawContours(frame, [cnt], -1, (0, 255, 0), 2)
            hull = cv2.convexHull(cnt)
            cv2.drawContours(frame, [hull], -1, (255, 0, 0), 2)
        
        # Info panel
        cv2.rectangle(frame, (10, 10), (300, 140), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (300, 140), (255, 255, 255), 2)
        
        cv2.putText(frame, "GESTURE DETECTION", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.0f}", (220, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Buffer bar
        pct = len(self.feature_buffer) / self.seq_len
        cv2.putText(frame, f"Buffer: {pct*100:.0f}%", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.rectangle(frame, (100, 50), (280, 65), (50, 50, 50), -1)
        cv2.rectangle(frame, (100, 50), (100 + int(180*pct), 65), (0, 255, 0), -1)
        
        # Prediction
        if pred_class is not None:
            label = PHASE_LABELS[pred_class]
            color = PHASE_COLORS[pred_class]
            cv2.putText(frame, f"Phase: {label}", (20, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"Conf: {confidence*100:.1f}%", (20, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.rectangle(frame, (100, 113), (100 + int(180*confidence), 128), color, -1)
        else:
            cv2.putText(frame, "Collecting data...", (20, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Instructions
        cv2.putText(frame, "Q=Quit | R=Reset | S=Screenshot", (10, h-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        return frame
    
    def run(self):
        print("\n" + "="*50)
        print("  LIVE HAND GESTURE DETECTION")
        print("="*50)
        print("\nControls: Q=Quit, R=Reset, S=Screenshot")
        print("Show your hands to the camera!\n")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("ERROR: Cannot open webcam!")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        prev_time = cv2.getTickCount()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            
            # Detect and extract
            hands, mask = self.detect_hands(frame)
            features = self.extract_features(frame, hands)
            pred_class, confidence = self.predict(features)
            
            # FPS
            curr_time = cv2.getTickCount()
            fps = cv2.getTickFrequency() / (curr_time - prev_time)
            prev_time = curr_time
            
            # Draw
            frame = self.draw_overlay(frame, hands, pred_class, confidence, fps)
            
            cv2.imshow("Live Gesture Detection", frame)
            cv2.imshow("Skin Mask", mask)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.feature_buffer.clear()
                print("Buffer reset!")
            elif key == ord('s'):
                cv2.imwrite("screenshot.png", frame)
                print("Screenshot saved!")
        
        cap.release()
        cv2.destroyAllWindows()
        print("Done!")


if __name__ == "__main__":
    weights = "results/gesture/lstm_32_best.weights.h5"
    detector = LiveGestureDetector(model_path=weights)
    detector.run()
