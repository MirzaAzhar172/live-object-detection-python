import cv2
from ultralytics import YOLO
import time
from collections import defaultdict, deque

print("Futuristic Object Detection System v2.0")
print("=" * 50)
print("Initializing...")

# Load YOLO model
print("Loading AI model...")
model = YOLO('yolov8n.pt')
print("✓ Model ready!")

# Class names
class_names = model.names

# Webcam setup - BIGGER RESOLUTION
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # Increased from 640
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)  # Increased from 480

# Tracking & smoothing
object_history = defaultdict(lambda: deque(maxlen=15))
fps_history = deque(maxlen=30)
prev_time = 0

# Detection settings
CONFIDENCE_THRESHOLD = 0.65  # Even higher for stability
MIN_BOX_SIZE = 30  # Ignore tiny detections

print("✓ System online!")
print("Press 'Q' to quit\n")

def smooth_detections(current_detections):
    """Smooth detection counts - prevent flickering"""
    smoothed = {}
    
    for obj_name, count in current_detections.items():
        object_history[obj_name].append(count)
        
        if len(object_history[obj_name]) >= 5:
            history_list = list(object_history[obj_name])
            smoothed[obj_name] = round(sum(history_list) / len(history_list))
        else:
            smoothed[obj_name] = count
    
    return smoothed

def draw_clean_box(frame, x1, y1, x2, y2, label, confidence):
    """Ultra minimal box - corners only"""
    corner_len = 20
    thickness = 2
    color = (0, 255, 255)  # Single cyan color for consistency
    
    # Draw 4 corners
    # Top-left
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, thickness)
    
    # Top-right
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, thickness)
    
    # Bottom-left
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, thickness)
    
    # Bottom-right
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, thickness)
    
    # Minimal label - top of box
    label_text = f"{label}"
    font_scale = 0.45
    font_thickness = 1
    
    text_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
    text_w, text_h = text_size
    
    # Label background - sleek
    label_y = y1 - 8 if y1 > 30 else y2 + text_h + 8
    cv2.rectangle(frame, 
                  (x1, label_y - text_h - 4), 
                  (x1 + text_w + 6, label_y), 
                  (0, 0, 0), -1)
    
    cv2.putText(frame, label_text, (x1 + 3, label_y - 4),
               cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, font_thickness)

while True:
    success, frame = cap.read()
    if not success:
        break
    
    h, w = frame.shape[:2]
    
    # Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
    prev_time = current_time
    fps_history.append(fps)
    smooth_fps = sum(fps_history) / len(fps_history) if fps_history else 0
    
    # Run detection
    results = model(frame, stream=True, verbose=False, conf=CONFIDENCE_THRESHOLD)
    
    # Collect detections
    current_detections = {}
    detection_details = []
    
    for result in results:
        boxes = result.boxes
        
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Ignore tiny boxes (noise)
            if (x2 - x1) < MIN_BOX_SIZE or (y2 - y1) < MIN_BOX_SIZE:
                continue
            
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = class_names[class_id]
            
            # Count
            if class_name in current_detections:
                current_detections[class_name] += 1
            else:
                current_detections[class_name] = 1
            
            detection_details.append({
                'box': (x1, y1, x2, y2),
                'name': class_name,
                'conf': confidence
            })
    
    # Smooth counts
    smoothed_objects = smooth_detections(current_detections)
    
    # Draw boxes - minimal & clean
    for det in detection_details:
        x1, y1, x2, y2 = det['box']
        draw_clean_box(frame, x1, y1, x2, y2, det['name'].title(), det['conf'])
    
    # === ULTRA CLEAN HEADER ===
    header_h = 60
    
    # Semi-transparent dark header
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, header_h), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    
    # Cyan accent line - thin & sleek
    cv2.line(frame, (0, header_h - 1), (w, header_h - 1), (0, 255, 255), 1)
    
    # Left side - Title
    cv2.putText(frame, "DETECTION RECOGNIZER - LIVE", (12, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    
    # Detection count - compact
    if smoothed_objects:
        y_pos = 45
        x_pos = 12
        
        sorted_objects = sorted(smoothed_objects.items(), key=lambda x: x[1], reverse=True)
        
        for i, (obj_name, count) in enumerate(sorted_objects[:3]):  # Max 3 types
            display_name = obj_name.replace('_', ' ').title()[:12]  # Truncate long names
            text = f"{display_name}: {count}"
            
            cv2.putText(frame, text, (x_pos, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
            
            x_pos += 130  # Horizontal layout
            
            if i >= 2:  # Max 3 items
                break
    else:
        cv2.putText(frame, "No objects", (12, 45),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 100, 100), 1)
    
    # Right side - FPS
    fps_text = f"FPS {smooth_fps:.0f}"
    cv2.circle(frame, (w - 70, 20), 4, (0, 255, 0), -1)
    cv2.putText(frame, fps_text, (w - 60, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    
    # === CLEAN FOOTER ===
    footer_h = 35
    
    # Left - Quit button
    cv2.rectangle(frame, (10, h - footer_h), (110, h - 8), (20, 20, 25), -1)
    cv2.rectangle(frame, (10, h - footer_h), (110, h - 8), (0, 255, 255), 1)
    cv2.putText(frame, "PRESS 'Q'", (18, h - 15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
    
    # Right - Status
    cv2.rectangle(frame, (w - 85, h - footer_h), (w - 10, h - 8), (20, 20, 25), -1)
    cv2.rectangle(frame, (w - 85, h - footer_h), (w - 10, h - 8), (0, 255, 0), 1)
    cv2.circle(frame, (w - 70, h - 19), 3, (0, 255, 0), -1)
    cv2.putText(frame, "LIVE", (w - 60, h - 15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)
    
    # Center - Detection info (optional)
    total_objects = sum(smoothed_objects.values())
    if total_objects > 0:
        center_text = f"{total_objects} Object{'s' if total_objects > 1 else ''}"
        text_size = cv2.getTextSize(center_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
        text_x = (w - text_size[0]) // 2
        
        cv2.rectangle(frame, (text_x - 5, h - footer_h), (text_x + text_size[0] + 5, h - 8), (20, 20, 25), -1)
        cv2.putText(frame, center_text, (text_x, h - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    
    cv2.imshow('PROTOTYPE - Object Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\n✓ System shutdown")