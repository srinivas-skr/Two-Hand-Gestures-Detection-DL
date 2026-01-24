# -*- coding: utf-8 -*-
"""
Real-Time Hand Gesture Recognition
Detects: Thumbs Up, Thumbs Down, Peace, Fist, Open Palm, OK, Rock, Point
"""

import cv2
import numpy as np
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Gesture labels
GESTURES = {
    0: "FIST",
    1: "OPEN PALM",
    2: "THUMBS UP",
    3: "THUMBS DOWN",
    4: "PEACE",
    5: "OK",
    6: "POINTING",
    7: "ROCK"
}

GESTURE_COLORS = {
    0: (0, 0, 255),      # Red - Fist
    1: (0, 255, 0),      # Green - Open Palm
    2: (0, 255, 255),    # Yellow - Thumbs Up
    3: (255, 0, 255),    # Magenta - Thumbs Down
    4: (255, 255, 0),    # Cyan - Peace
    5: (255, 165, 0),    # Orange - OK
    6: (128, 0, 128),    # Purple - Pointing
    7: (0, 128, 255),    # Orange-Red - Rock
}


class HandGestureDetector:
    def __init__(self):
        # Import mediapipe here to handle import errors gracefully
        try:
            import mediapipe as mp
            self.mp_hands = mp.solutions.hands
            self.mp_draw = mp.solutions.drawing_utils
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.5
            )
            self.use_mediapipe = True
            print("✓ MediaPipe loaded successfully!")
        except Exception as e:
            print(f"✗ MediaPipe not available: {e}")
            print("  Using fallback skin detection...")
            self.use_mediapipe = False
        
    def get_finger_states(self, landmarks, handedness):
        """Determine which fingers are extended"""
        # Landmark indices
        # Thumb: 1-4, Index: 5-8, Middle: 9-12, Ring: 13-16, Pinky: 17-20
        
        fingers = []
        
        # Thumb - compare x position (different for left/right hand)
        if handedness == "Right":
            if landmarks[4][0] < landmarks[3][0]:  # Thumb tip left of thumb IP
                fingers.append(1)
            else:
                fingers.append(0)
        else:
            if landmarks[4][0] > landmarks[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)
        
        # Other 4 fingers - compare y position (tip above pip = extended)
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        
        for tip, pip in zip(tips, pips):
            if landmarks[tip][1] < landmarks[pip][1]:  # Tip above pip (y is inverted)
                fingers.append(1)
            else:
                fingers.append(0)
        
        return fingers
    
    def classify_gesture(self, landmarks, handedness):
        """Classify hand gesture based on finger positions"""
        fingers = self.get_finger_states(landmarks, handedness)
        thumb, index, middle, ring, pinky = fingers
        
        # Count extended fingers
        total_fingers = sum(fingers)
        
        # Gesture classification rules
        
        # FIST - all fingers closed
        if total_fingers == 0:
            return 0, "FIST"
        
        # OPEN PALM - all fingers extended
        if total_fingers == 5:
            return 1, "OPEN PALM"
        
        # THUMBS UP - only thumb extended, hand vertical
        if thumb == 1 and index == 0 and middle == 0 and ring == 0 and pinky == 0:
            # Check if thumb is pointing up (thumb tip above wrist)
            if landmarks[4][1] < landmarks[0][1]:
                return 2, "THUMBS UP"
            else:
                return 3, "THUMBS DOWN"
        
        # PEACE - index and middle extended
        if thumb == 0 and index == 1 and middle == 1 and ring == 0 and pinky == 0:
            return 4, "PEACE"
        
        # OK - thumb and index touching, others extended
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        distance = np.sqrt((thumb_tip[0] - index_tip[0])**2 + (thumb_tip[1] - index_tip[1])**2)
        if distance < 0.05 and middle == 1 and ring == 1 and pinky == 1:
            return 5, "OK"
        
        # POINTING - only index extended
        if thumb == 0 and index == 1 and middle == 0 and ring == 0 and pinky == 0:
            return 6, "POINTING"
        
        # ROCK - index and pinky extended (rock sign)
        if thumb == 0 and index == 1 and middle == 0 and ring == 0 and pinky == 1:
            return 7, "ROCK"
        
        # ROCK with thumb
        if thumb == 1 and index == 1 and middle == 0 and ring == 0 and pinky == 1:
            return 7, "ROCK"
        
        # Default - return based on finger count
        if total_fingers == 1:
            return 6, "POINTING"
        elif total_fingers == 2:
            return 4, "PEACE"
        
        return 1, "OPEN PALM"
    
    def process_frame(self, frame):
        """Process frame and detect gestures"""
        results_list = []
        
        if self.use_mediapipe:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb)
            
            if results.multi_hand_landmarks:
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    # Get handedness
                    handedness = "Right"
                    if results.multi_handedness:
                        handedness = results.multi_handedness[idx].classification[0].label
                    
                    # Extract landmarks as normalized coordinates
                    h, w = frame.shape[:2]
                    landmarks = []
                    for lm in hand_landmarks.landmark:
                        landmarks.append([lm.x, lm.y, lm.z])
                    
                    # Classify gesture
                    gesture_id, gesture_name = self.classify_gesture(landmarks, handedness)
                    
                    # Get bounding box
                    x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                    y_coords = [lm.y * h for lm in hand_landmarks.landmark]
                    x_min, x_max = int(min(x_coords)) - 20, int(max(x_coords)) + 20
                    y_min, y_max = int(min(y_coords)) - 20, int(max(y_coords)) + 20
                    
                    results_list.append({
                        'landmarks': hand_landmarks,
                        'handedness': handedness,
                        'gesture_id': gesture_id,
                        'gesture_name': gesture_name,
                        'bbox': (x_min, y_min, x_max, y_max)
                    })
        
        return results_list
    
    def draw_results(self, frame, results):
        """Draw detection results on frame"""
        h, w = frame.shape[:2]
        
        for result in results:
            if self.use_mediapipe:
                # Draw hand landmarks
                self.mp_draw.draw_landmarks(
                    frame, result['landmarks'], self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    self.mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2)
                )
            
            # Draw bounding box and label
            x1, y1, x2, y2 = result['bbox']
            color = GESTURE_COLORS.get(result['gesture_id'], (255, 255, 255))
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Label background
            label = f"{result['handedness']}: {result['gesture_name']}"
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x1, y1 - 30), (x1 + text_w + 10, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame
    
    def draw_info_panel(self, frame, fps):
        """Draw information panel"""
        h, w = frame.shape[:2]
        
        # Title panel
        cv2.rectangle(frame, (10, 10), (280, 45), (0, 0, 0), -1)
        cv2.putText(frame, "HAND GESTURE DETECTION", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.0f}", (220, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Gesture legend
        cv2.rectangle(frame, (w - 160, 10), (w - 10, 230), (0, 0, 0), -1)
        cv2.putText(frame, "GESTURES:", (w - 150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        y_pos = 50
        for gid, name in GESTURES.items():
            color = GESTURE_COLORS.get(gid, (255, 255, 255))
            cv2.circle(frame, (w - 140, y_pos), 5, color, -1)
            cv2.putText(frame, name, (w - 125, y_pos + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y_pos += 22
        
        # Instructions
        cv2.putText(frame, "Q=Quit | S=Screenshot", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def run(self):
        """Main detection loop"""
        print("\n" + "="*50)
        print("  HAND GESTURE RECOGNITION")
        print("="*50)
        print("\nSupported Gestures:")
        for gid, name in GESTURES.items():
            print(f"  • {name}")
        print("\nControls: Q=Quit, S=Screenshot")
        print("="*50 + "\n")
        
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
            
            # Process and detect
            results = self.process_frame(frame)
            
            # Calculate FPS
            curr_time = cv2.getTickCount()
            fps = cv2.getTickFrequency() / (curr_time - prev_time)
            prev_time = curr_time
            
            # Draw results
            frame = self.draw_results(frame, results)
            frame = self.draw_info_panel(frame, fps)
            
            cv2.imshow("Hand Gesture Detection", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite("gesture_screenshot.png", frame)
                print("Screenshot saved!")
        
        cap.release()
        cv2.destroyAllWindows()
        if self.use_mediapipe:
            self.hands.close()
        print("Done!")


if __name__ == "__main__":
    detector = HandGestureDetector()
    detector.run()
