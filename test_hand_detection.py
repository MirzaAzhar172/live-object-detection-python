import cv2
import mediapipe as mp

print("Starting hand detection...")
print("Tekan 'q' untuk quit")

# Initialize MediaPipe hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Setup hand detection
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
)

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: Tak dapat buka webcam!")
else:
    print("✅ Webcam ready! Tunjuk tangan kau depan camera")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Tak dapat baca frame")
            break
        
        # Flip frame supaya macam mirror
        frame = cv2.flip(frame, 1)
        
        # Convert BGR to RGB (MediaPipe guna RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect hands
        results = hands.process(rgb_frame)
        
        # Draw hand landmarks kalau ada
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    mp_hands.HAND_CONNECTIONS
                )
            status = "Hand Detected!"
        else:
            status = "No hand detected"
        
        # Display status
        cv2.putText(frame, status, (10, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.putText(frame, "Press 'q' to quit", (10, 450), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show frame
        cv2.imshow('Hand Detection Test', frame)
        
        # Quit kalau tekan 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Cleanup
cap.release()
cv2.destroyAllWindows()
hands.close()
print("✅ Test complete!")