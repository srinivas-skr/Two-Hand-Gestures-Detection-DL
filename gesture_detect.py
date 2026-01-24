# -*- coding: utf-8 -*-
"""
Simple Hand Gesture Recognition using cvzone
No dependency conflicts - just works!
"""

import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector

# Gesture labels
GESTURES = ["FIST", "OPEN PALM", "THUMBS UP", "THUMBS DOWN", "PEACE", "OK", "POINTING", "ROCK"]
COLORS = [(0,0,255), (0,255,0), (0,255,255), (255,0,255), (255,255,0), (255,165,0), (128,0,128), (0,128,255)]


def get_gesture(fingers, lmList):
    """Classify gesture based on finger states"""
    if not fingers or len(fingers) < 5:
        return None, None
    
    thumb, index, middle, ring, pinky = fingers
    total = sum(fingers)
    
    # FIST
    if total == 0:
        return 0, "FIST"
    
    # OPEN PALM
    if total == 5:
        return 1, "OPEN PALM"
    
    # THUMBS UP/DOWN
    if thumb == 1 and index == 0 and middle == 0 and ring == 0 and pinky == 0:
        if lmList and len(lmList) > 4:
            if lmList[4][2] < lmList[0][2]:  # Thumb tip above wrist
                return 2, "THUMBS UP"
            else:
                return 3, "THUMBS DOWN"
    
    # PEACE
    if thumb == 0 and index == 1 and middle == 1 and ring == 0 and pinky == 0:
        return 4, "PEACE"
    
    # POINTING
    if index == 1 and middle == 0 and ring == 0 and pinky == 0:
        return 6, "POINTING"
    
    # ROCK
    if index == 1 and middle == 0 and ring == 0 and pinky == 1:
        return 7, "ROCK"
    
    # OK - check distance between thumb and index
    if lmList and len(lmList) > 8:
        dist = np.sqrt((lmList[4][1] - lmList[8][1])**2 + (lmList[4][2] - lmList[8][2])**2)
        if dist < 40 and middle == 1:
            return 5, "OK"
    
    return 1, "OPEN PALM"


def main():
    print("\n" + "="*50)
    print("  HAND GESTURE RECOGNITION")
    print("="*50)
    print("\nGestures: FIST, OPEN PALM, THUMBS UP/DOWN,")
    print("          PEACE, OK, POINTING, ROCK")
    print("\nQ = Quit, S = Screenshot")
    print("="*50 + "\n")
    
    cap = cv2.VideoCapture(0)
    cap.set(3, 640)
    cap.set(4, 480)
    
    detector = HandDetector(detectionCon=0.8, maxHands=2)
    
    while True:
        success, img = cap.read()
        if not success:
            break
        
        img = cv2.flip(img, 1)
        hands, img = detector.findHands(img, draw=True)
        
        h, w = img.shape[:2]
        
        # Info panel
        cv2.rectangle(img, (10, 10), (250, 40), (0, 0, 0), -1)
        cv2.putText(img, "HAND GESTURE DETECTION", (15, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        
        if hands:
            for hand in hands:
                lmList = hand["lmList"]
                fingers = detector.fingersUp(hand)
                handType = hand["type"]
                bbox = hand["bbox"]
                
                gesture_id, gesture_name = get_gesture(fingers, lmList)
                
                if gesture_name:
                    color = COLORS[gesture_id]
                    x, y, bw, bh = bbox
                    
                    # Draw label
                    label = f"{handType}: {gesture_name}"
                    cv2.rectangle(img, (x, y - 35), (x + len(label) * 12, y), color, -1)
                    cv2.putText(img, label, (x + 5, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Instructions
        cv2.putText(img, "Q=Quit | S=Screenshot", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        cv2.imshow("Hand Gesture Detection", img)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite("gesture_screenshot.png", img)
            print("Screenshot saved!")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Done!")


if __name__ == "__main__":
    main()
