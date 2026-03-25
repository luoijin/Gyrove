import cv2
import time

# Load OpenCV's Haar Cascade classifiers
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# For hand detection, we'll use skin color detection
def detect_skin(frame):
    # Convert to HSV color space
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define skin color range in HSV
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    # Create mask for skin color
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Apply morphological operations to clean up the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    return mask

import numpy as np

# Start webcam
capture = cv2.VideoCapture(0)
previousTime = 0

print("Starting webcam... Press 'q' to quit")

while True:
    ret, frame = capture.read()
    
    if not ret: 
        print("Failed to grab frame")
        break

    # Resize frame
    
    frame = cv2.resize(frame, (800, 600))
    
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    # Draw rectangles around faces
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 255), 2)
        
        # Detect eyes within face region
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray)
        
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
    
    # Detect hands using skin color
    skin_mask = detect_skin(frame)
    
    # Find contours of skin regions
    contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw contours for potential hands (filter by size)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 3000:  # Filter small regions
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Draw contour and bounding box
            cv2.drawContours(frame, [contour], -1, (0, 255, 255), 2)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
            cv2.putText(frame, "Hand", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Calculate FPS
    currentTime = time.time()
    fps = 1 / (currentTime - previousTime) if previousTime != 0 else 0
    previousTime = currentTime

    cv2.putText(frame, f"{int(fps)} FPS", (10, 70),
                cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)

    # Display
    cv2.imshow("Face and Hand Detection", frame)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()