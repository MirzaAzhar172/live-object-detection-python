import cv2
import mediapipe as mp
import webbrowser
import time

print("Hand Gesture YouTube Search - Stable Version")
print("FIST=Toggle | POINT=Select | PEACE=Type | 5=Search")

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
)

# Keyboard
keyboard_keys = [
    ['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P'],
    ['A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L'],
    ['Z', 'X', 'C', 'V', 'B', 'N', 'M'],
    ['SPC', 'DEL', 'CLR']
]

# State
show_keyboard = False
typed_text = ""
selected_key = None
last_gesture = -1
last_click_time = 0
click_cooldown = 0.8  # Increased from 0.6

# Gesture cooldowns - prevent rapid triggering
last_keyboard_toggle = 0
keyboard_toggle_cooldown = 2.5  # Increased to 2.5s - prevent accidental close
last_search_time = 0
search_cooldown = 2.0
last_type_time = 0  # Track when user last typed

# Selection stability
selection_start_time = 0
selection_threshold = 0.3
last_key_under_finger = None

# Gesture history for stability (prevent false detections)
gesture_history = []
gesture_history_size = 7  # Increased from 5 to 7 frames

def get_stable_gesture(current_fingers):
    """Only return gesture if it's stable across multiple frames"""
    gesture_history.append(current_fingers)
    if len(gesture_history) > gesture_history_size:
        gesture_history.pop(0)
    
    # If we don't have enough history yet, return -1
    if len(gesture_history) < gesture_history_size:
        return -1
    
    # Check if gesture is consistent - need 6 out of 7 frames
    if gesture_history.count(current_fingers) >= 6:
        return current_fingers
    
    return -1  # Unstable gesture

def count_fingers(hand_landmarks):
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

def get_finger_position(hand_landmarks, frame_shape):
    h, w, _ = frame_shape
    index_tip = hand_landmarks.landmark[8]
    x = int(index_tip.x * w)
    y = int(index_tip.y * h)
    return (x, y)

def draw_minimal_keyboard(frame):
    """Ultra minimal keyboard - bottom right corner"""
    key_size = 30
    gap = 4
    
    # Far right, bottom
    start_x = frame.shape[1] - 340
    start_y = frame.shape[0] - 145
    
    # Very subtle background
    overlay = frame.copy()
    cv2.rectangle(overlay, 
                  (start_x - 5, start_y - 5),
                  (frame.shape[1] - 5, frame.shape[0] - 5),
                  (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    for row_idx, row in enumerate(keyboard_keys):
        x = start_x
        if row_idx == 1:
            x += 15
        elif row_idx == 2:
            x += 30
        
        for key in row:
            if key == 'SPC':
                w = key_size * 2
            elif key in ['DEL', 'CLR']:
                w = key_size + 10
            else:
                w = key_size
            
            y = start_y + row_idx * (key_size + gap)
            
            # Minimal styling
            if key == selected_key:
                color = (0, 200, 0)
                border = (255, 255, 255)
                thickness = 2
            else:
                color = (50, 50, 50)
                border = (120, 120, 120)
                thickness = 1
            
            cv2.rectangle(frame, (x, y), (x + w, y + key_size), color, -1)
            cv2.rectangle(frame, (x, y), (x + w, y + key_size), border, thickness)
            
            # Text
            font_scale = 0.35 if len(key) > 2 else 0.45
            text_size = cv2.getTextSize(key, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0]
            text_x = x + (w - text_size[0]) // 2
            text_y = y + (key_size + text_size[1]) // 2
            
            cv2.putText(frame, key, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (220, 220, 220), 1)
            
            x += w + gap

def get_key_at_pos(x, y, frame_shape):
    """Get key with exact boundaries"""
    key_size = 30
    gap = 4
    start_x = frame_shape[1] - 340
    start_y = frame_shape[0] - 145
    
    for row_idx, row in enumerate(keyboard_keys):
        x_pos = start_x
        if row_idx == 1:
            x_pos += 15
        elif row_idx == 2:
            x_pos += 30
        
        for key in row:
            if key == 'SPC':
                w = key_size * 2
            elif key in ['DEL', 'CLR']:
                w = key_size + 10
            else:
                w = key_size
            
            y_pos = start_y + row_idx * (key_size + gap)
            
            buffer = 3
            if (x_pos - buffer <= x <= x_pos + w + buffer and 
                y_pos - buffer <= y <= y_pos + key_size + buffer):
                return key
            
            x_pos += w + gap
    
    return None

# Webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Ready! Make FIST to show keyboard")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
    
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    
    current_fingers = 0
    finger_pos = None
    current_time = time.time()
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Minimal hand drawing
            mp_drawing.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(100,200,100), thickness=1, circle_radius=2),
                mp_drawing.DrawingSpec(color=(180,180,180), thickness=1)
            )
            
            current_fingers = count_fingers(hand_landmarks)
            finger_pos = get_finger_position(hand_landmarks, frame.shape)
            
            # Small pointer only when pointing
            if current_fingers == 1 and show_keyboard:
                cv2.circle(frame, finger_pos, 7, (255, 100, 255), -1)
                cv2.circle(frame, finger_pos, 9, (255, 255, 255), 1)
    
    # Get stable gesture (prevents false detections)
    stable_gesture = get_stable_gesture(current_fingers)
    
    # Toggle keyboard - FIST (with EXTRA protection)
    # Don't allow toggle if user just typed something (within 2 seconds)
    time_since_typing = current_time - last_type_time
    can_toggle = (time_since_typing > 2.0 or last_type_time == 0)
    
    if stable_gesture == 0 and last_gesture != 0 and can_toggle:
        if current_time - last_keyboard_toggle > keyboard_toggle_cooldown:
            show_keyboard = not show_keyboard
            selected_key = None
            last_key_under_finger = None
            last_keyboard_toggle = current_time
            print(f"Keyboard: {'ON' if show_keyboard else 'OFF'}")
    
    # Select key - POINT with stability (ONLY when keyboard is shown)
    if stable_gesture == 1 and finger_pos and show_keyboard:
        key_under_finger = get_key_at_pos(finger_pos[0], finger_pos[1], frame.shape)
        
        if key_under_finger:
            # Require hovering for a bit to confirm selection
            if key_under_finger == last_key_under_finger:
                if current_time - selection_start_time >= selection_threshold:
                    if selected_key != key_under_finger:
                        selected_key = key_under_finger
                        print(f"Selected: {selected_key}")
            else:
                last_key_under_finger = key_under_finger
                selection_start_time = current_time
        else:
            last_key_under_finger = None
    else:
        last_key_under_finger = None
    
    # Type key - PEACE (with cooldown)
    if stable_gesture == 2 and last_gesture != 2:
        if selected_key and current_time - last_click_time > click_cooldown:
            if selected_key == 'SPC':
                typed_text += ' '
                print(f"→ '{typed_text}'")
            elif selected_key == 'DEL':
                typed_text = typed_text[:-1]
                print(f"→ '{typed_text}'")
            elif selected_key == 'CLR':
                typed_text = ''
                print(f"→ ''")
            else:
                typed_text += selected_key
                print(f"→ '{typed_text}'")
            
            last_click_time = current_time
            last_type_time = current_time  # Track typing time
    
    # Search YouTube - FIVE (with cooldown and confirmation)
    if stable_gesture == 5 and last_gesture != 5:
        if current_time - last_search_time > search_cooldown:
            if typed_text.strip():
                search_query = typed_text.replace(' ', '+')
                url = f"https://www.youtube.com/results?search_query={search_query}"
                webbrowser.open(url)
                print(f"🔍 Searching: '{typed_text}'")
                last_search_time = current_time
            else:
                print("No text to search")
    
    last_gesture = stable_gesture
    
    # MINIMAL UI
    
    # Clean header bar at top
    header_height = 35
    cv2.rectangle(frame, (0, 0), (w, header_height), (25, 25, 25), -1)
    cv2.line(frame, (0, header_height), (w, header_height), (60, 60, 60), 1)
    
    # Display typed text in header
    display_text = typed_text if len(typed_text) <= 35 else "..." + typed_text[-32:]
    text_to_show = display_text if typed_text else "Do your search"
    text_color = (220, 220, 220) if typed_text else (100, 100, 100)
    
    cv2.putText(frame, text_to_show, (10, 23),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1)
    
    # Gesture indicator - top right in header
    gesture_icons = {0: "✊", 1: "☝", 2: "✌", 5: "🖐"}
    if stable_gesture in gesture_icons:
        cv2.putText(frame, gesture_icons[stable_gesture], (w - 35, 23),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
    
    # Instruction button - bottom left
    instruction_text = "Press 'Q' to Quit"
    cv2.rectangle(frame, (10, h - 35), (150, h - 10), (30, 30, 30), -1)
    cv2.rectangle(frame, (10, h - 35), (150, h - 10), (80, 80, 80), 1)
    cv2.putText(frame, instruction_text, (18, h - 17),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    
    # Show cooldown indicator if gesture blocked
    if stable_gesture == 0 and (current_time - last_keyboard_toggle < keyboard_toggle_cooldown):
        remaining = keyboard_toggle_cooldown - (current_time - last_keyboard_toggle)
        cooldown_text = f"Wait {remaining:.1f}s to toggle"
        cv2.putText(frame, cooldown_text, (w // 2 - 80, h // 2),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 100), 2)
    
    # Show typing protection message
    if stable_gesture == 0 and not can_toggle and show_keyboard:
        protection_text = "Typing protection active"
        cv2.putText(frame, protection_text, (w // 2 - 100, h // 2 + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 200, 255), 2)
    
    if stable_gesture == 5 and (current_time - last_search_time < search_cooldown):
        remaining = search_cooldown - (current_time - last_search_time)
        cooldown_text = f"Wait {remaining:.1f}s to search"
        cv2.putText(frame, cooldown_text, (w // 2 - 80, h // 2),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 100), 2)
    
    # Keyboard
    if show_keyboard:
        draw_minimal_keyboard(frame)
    
    cv2.imshow('Gesture YouTube', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
print("Done!")