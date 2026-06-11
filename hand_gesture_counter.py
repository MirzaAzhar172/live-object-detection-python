import cv2
import mediapipe as mp
import numpy as np
from datetime import datetime

print("Futuristic Hand Gesture Counter with Motion Tracking")
print("Press 'Q' to quit")

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
)

# Motion tracking variables
prev_hand_position = None
motion_detected = False
motion_timer = 0

def count_fingers(hand_landmarks):
    """Count fingers up"""
    landmarks = hand_landmarks.landmark
    fingers_up = 0
    
    # Thumb
    if landmarks[4].x < landmarks[3].x:
        fingers_up += 1
    
    # Other fingers
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]
    
    for tip, pip in zip(finger_tips, finger_pips):
        if landmarks[tip].y < landmarks[pip].y:
            fingers_up += 1
    
    return fingers_up

def detect_middle_finger(hand_landmarks):
    """Detect middle finger gesture (rude sign)"""
    landmarks = hand_landmarks.landmark
    
    # Middle finger extended
    middle_up = landmarks[12].y < landmarks[10].y
    
    # Other fingers closed (except thumb)
    index_down = landmarks[8].y > landmarks[6].y
    ring_down = landmarks[16].y > landmarks[14].y
    pinky_down = landmarks[20].y > landmarks[18].y
    
    # Middle finger only up
    if middle_up and index_down and ring_down and pinky_down:
        return True
    return False

def detect_pointing(hand_landmarks):
    """Detect pointing at camera (index finger forward)"""
    landmarks = hand_landmarks.landmark
    
    # Index finger extended
    index_up = landmarks[8].y < landmarks[6].y
    
    # Other fingers closed
    middle_down = landmarks[12].y > landmarks[10].y
    ring_down = landmarks[16].y > landmarks[14].y
    pinky_down = landmarks[20].y > landmarks[18].y
    
    # Index finger tip closer to camera (larger in frame = closer)
    index_tip_z = landmarks[8].z
    wrist_z = landmarks[0].z
    
    # Pointing forward if index is much closer than wrist
    pointing_forward = (wrist_z - index_tip_z) > 0.1
    
    if index_up and middle_down and ring_down and pinky_down and pointing_forward:
        return True
    return False

def detect_mini_heart(hand_landmarks):
    """Detect mini heart/love sign (thumb and index forming heart shape)"""
    landmarks = hand_landmarks.landmark
    
    # Get positions
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    
    # Calculate distance between thumb and index tips
    tip_distance = ((thumb_tip.x - index_tip.x)**2 + (thumb_tip.y - index_tip.y)**2)**0.5
    
    # Other fingers down
    middle_down = landmarks[12].y > landmarks[10].y
    ring_down = landmarks[16].y > landmarks[14].y
    pinky_down = landmarks[20].y > landmarks[18].y
    
    # Tips close together (forming heart top)
    if tip_distance < 0.1 and middle_down and ring_down and pinky_down:
        return True
    return False

def get_hand_center(hand_landmarks):
    """Get center position of hand (wrist position)"""
    wrist = hand_landmarks.landmark[0]
    return (wrist.x, wrist.y)

def calculate_motion(current_pos, prev_pos):
    """Calculate motion between two positions"""
    if prev_pos is None:
        return 0
    
    dx = current_pos[0] - prev_pos[0]
    dy = current_pos[1] - prev_pos[1]
    motion = (dx**2 + dy**2)**0.5
    
    return motion

def get_gesture_name(fingers_count):
    """Get gesture name"""
    gestures = {
        0: "FIST",
        1: "ONE",
        2: "PEACE",
        3: "THREE",
        4: "FOUR",
        5: "OPEN"
    }
    return gestures.get(fingers_count, "UNKNOWN")

def draw_motion_trail(frame, hand_landmarks, motion_active):
    """Draw motion trail behind hand"""
    if not motion_active:
        return
    
    h, w, _ = frame.shape
    wrist = hand_landmarks.landmark[0]
    x, y = int(wrist.x * w), int(wrist.y * h)
    
    # Draw glowing trail circle
    cv2.circle(frame, (x, y), 40, (0, 255, 255), 2)
    cv2.circle(frame, (x, y), 35, (0, 200, 200), 1)

def draw_futuristic_ui(frame, gesture_name, fingers, is_rude, is_pointing, is_heart, motion_active):
    """Draw futuristic minimalist UI"""
    h, w, _ = frame.shape
    
    # === TOP HEADER - Slim & Futuristic ===
    header_h = 50
    
    # Dark gradient background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, header_h), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    
    # Accent line color based on gesture
    if is_rude:
        line_color = (0, 0, 255)  # Red
    elif is_pointing:
        line_color = (0, 165, 255)  # Orange
    elif is_heart:
        line_color = (255, 105, 180)  # Pink
    elif motion_active:
        line_color = (0, 255, 0)  # Green for motion
    else:
        line_color = (0, 255, 255)  # Cyan
    
    cv2.line(frame, (0, header_h-2), (w, header_h-2), line_color, 2)
    
    # Header text - clean messages without ???
    if is_rude:
        status_text = "HEY!!! YOU SHOULD BEHAVE!!"
        status_color = (0, 0, 255)
    elif is_pointing:
        status_text = "POINTING? WHAT'S YOUR PROBLEM?"
        status_color = (0, 165, 255)
    elif is_heart:
        status_text = "YOU'RE GREAT"
        status_color = (255, 105, 180)
    elif motion_active:
        status_text = "CONDITION: DETECTING SIGN..."
        status_color = (0, 255, 0)
    else:
        status_text = f"GESTURE/MOTION: {gesture_name}"
        status_color = (0, 255, 255)
    
    cv2.putText(frame, status_text, (20, 32),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
    
    # === MOTION INDICATOR - Top right corner ===
    if motion_active:
        motion_x = w - 150
        motion_y = 32
        cv2.circle(frame, (motion_x, motion_y - 5), 8, (0, 255, 0), -1)
        cv2.putText(frame, "MOTION", (motion_x + 15, motion_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # === FINGER COUNT DISPLAY - Right side, futuristic ===
    if not is_rude and not is_pointing and not is_heart and not motion_active and fingers > 0:
        # Hexagon background for number
        count_x = w - 100
        count_y = 100
        
        # Glowing circle
        cv2.circle(frame, (count_x, count_y), 35, (0, 255, 255), 2)
        cv2.circle(frame, (count_x, count_y), 30, (0, 100, 100), -1)
        
        # Number
        cv2.putText(frame, str(fingers), (count_x - 15, count_y + 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        
        # Label below
        cv2.putText(frame, "FINGERS", (count_x - 35, count_y + 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    
    # === RUDE SIGN WARNING - Center screen ===
    if is_rude:
        # Flashing red warning
        warning_overlay = frame.copy()
        cv2.rectangle(warning_overlay, (w//4, h//3), (3*w//4, 2*h//3), (0, 0, 100), -1)
        cv2.addWeighted(warning_overlay, 0.3, frame, 0.7, 0, frame)
        
        cv2.rectangle(frame, (w//4, h//3), (3*w//4, 2*h//3), (0, 0, 255), 3)
        
        cv2.putText(frame, "WARNING!!", (w//2 - 90, h//2 - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.putText(frame, "RUDE SIGN", (w//2 - 85, h//2 + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, "BE RESPECTFUL", (w//2 - 100, h//2 + 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    
    # === POINTING WARNING - Center screen ===
    if is_pointing:
        warning_overlay = frame.copy()
        cv2.rectangle(warning_overlay, (w//4, h//3), (3*w//4, 2*h//3), (0, 80, 100), -1)
        cv2.addWeighted(warning_overlay, 0.3, frame, 0.7, 0, frame)
        
        cv2.rectangle(frame, (w//4, h//3), (3*w//4, 2*h//3), (0, 165, 255), 3)
        
        cv2.putText(frame, "POINTING?", (w//2 - 90, h//2 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 165, 255), 3)
        cv2.putText(frame, "WHAT'S YOUR", (w//2 - 110, h//2 + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(frame, "PROBLEM?", (w//2 - 80, h//2 + 55),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    
    # === HEART/LOVE SIGN - Center screen ===
    if is_heart:
        heart_overlay = frame.copy()
        cv2.rectangle(heart_overlay, (w//4, h//3), (3*w//4, 2*h//3), (100, 50, 100), -1)
        cv2.addWeighted(heart_overlay, 0.3, frame, 0.7, 0, frame)
        
        cv2.rectangle(frame, (w//4, h//3), (3*w//4, 2*h//3), (255, 105, 180), 3)
        
        cv2.putText(frame, "SWEET!", (w//2 - 60, h//2),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 105, 180), 3)
        cv2.putText(frame, "<3", (w//2 - 90, h//2 + 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 182, 193), 3)
        cv2.putText(frame, "<3", (w//2 + 40, h//2 + 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 182, 193), 3)
    
    # === QUIT BUTTON - Bottom left ===
    button_x, button_y = 15, h - 40
    button_w, button_h = 120, 30
    
    cv2.rectangle(frame, (button_x, button_y), 
                 (button_x + button_w, button_y + button_h), 
                 (20, 20, 25), -1)
    cv2.rectangle(frame, (button_x, button_y), 
                 (button_x + button_w, button_y + button_h), 
                 (0, 255, 255), 1)
    
    cv2.putText(frame, "PRESS 'Q'", (button_x + 10, button_y + 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    # === DATE/TIME DISPLAY - Bottom center ===
    now = datetime.now()
    date_str = now.strftime("%d/%m/%Y")
    time_str = now.strftime("%H:%M:%S")
    
    # Container for date/time
    datetime_w = 200
    datetime_h = 30
    datetime_x = (w - datetime_w) // 2
    datetime_y = h - 40
    
    # Draw container
    cv2.rectangle(frame, (datetime_x, datetime_y),
                 (datetime_x + datetime_w, datetime_y + datetime_h),
                 (20, 20, 25), -1)
    cv2.rectangle(frame, (datetime_x, datetime_y),
                 (datetime_x + datetime_w, datetime_y + datetime_h),
                 (0, 255, 255), 1)
    
    # Date and time in one line
    datetime_text = f"{date_str} | {time_str}"
    text_size = cv2.getTextSize(datetime_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
    text_x = datetime_x + (datetime_w - text_size[0]) // 2
    text_y = datetime_y + 20
    
    cv2.putText(frame, datetime_text, (text_x, text_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    
    # === LIVE INDICATOR - Bottom right with container ===
    live_w = 80
    live_h = 30
    live_x = w - live_w - 15
    live_y = h - 40
    
    # Draw container
    cv2.rectangle(frame, (live_x, live_y),
                 (live_x + live_w, live_y + live_h),
                 (20, 20, 25), -1)
    cv2.rectangle(frame, (live_x, live_y),
                 (live_x + live_w, live_y + live_h),
                 (0, 255, 0), 1)  # Green border
    
    # Live dot and text
    dot_x = live_x + 15
    dot_y = live_y + 15
    cv2.circle(frame, (dot_x, dot_y), 5, (0, 255, 0), -1)
    cv2.putText(frame, "LIVE", (dot_x + 12, dot_y + 5),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

# Webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("System ready. Move your hand to activate motion tracking!")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
    
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    
    gesture_name = "NONE"
    fingers = 0
    is_rude = False
    is_pointing = False
    is_heart = False
    current_hand_position = None
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Get current hand position
            current_hand_position = get_hand_center(hand_landmarks)
            
            # Calculate motion
            motion = calculate_motion(current_hand_position, prev_hand_position)
            
            # Motion detected if movement > threshold
            if motion > 0.02:  # Threshold for motion detection
                motion_detected = True
                motion_timer = 15  # Show "DETECTING SIGN" for 15 frames
            
            # Draw motion trail
            draw_motion_trail(frame, hand_landmarks, motion_detected and motion_timer > 0)
            
            # Draw minimal hand landmarks - futuristic style
            mp_drawing.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=1, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0, 200, 200), thickness=1)
            )
            
            # Only detect gestures when motion stops or slows down
            if motion < 0.01:  # Hand is stable
                # Check special gestures first (priority order)
                is_rude = detect_middle_finger(hand_landmarks)
                
                if not is_rude:
                    is_pointing = detect_pointing(hand_landmarks)
                
                if not is_rude and not is_pointing:
                    is_heart = detect_mini_heart(hand_landmarks)
                
                if not is_rude and not is_pointing and not is_heart:
                    # Count fingers for normal gestures
                    fingers = count_fingers(hand_landmarks)
                    gesture_name = get_gesture_name(fingers)
                
                motion_detected = False
            
            # Update previous position
            prev_hand_position = current_hand_position
    else:
        # No hand detected
        prev_hand_position = None
        motion_detected = False
        motion_timer = 0
    
    # Decrease motion timer
    if motion_timer > 0:
        motion_timer -= 1
    
    # Draw futuristic UI
    draw_futuristic_ui(frame, gesture_name, fingers, is_rude, is_pointing, is_heart, 
                      motion_detected or motion_timer > 0)
    
    cv2.imshow('PROTOTYPE - HAND GESTURE/SIGN MOTION', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
print("System shutdown. Goodbye!")