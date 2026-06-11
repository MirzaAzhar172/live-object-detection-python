import cv2
import numpy

print("=" * 50)
print("✅ OpenCV & NumPy imported!")
print("=" * 50)
print("OpenCV version:", cv2.__version__)
print("NumPy version:", numpy.__version__)
print("=" * 50)

# Test webcam
print("Testing webcam... (Tekan 'q' untuk quit)")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Webcam tak dapat dibuka")
else:
    print("✅ Webcam okay!")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, "OpenCV Test - Press 'q' to quit", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, (0, 255, 0), 2)
        
        cv2.imshow('OpenCV Test', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("✅ OpenCV test complete!")