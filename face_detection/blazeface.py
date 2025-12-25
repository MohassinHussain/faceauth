import cv2

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def detect_face(frame):
    """
    Detects faces using Haar Cascade and returns the first cropped face.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    
    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        
        # Add 20% padding to provide more context for liveness detection
        pad_w = int(w * 0.2)
        pad_h = int(h * 0.2)
        
        y1 = max(0, y - pad_h)
        y2 = min(frame.shape[0], y + h + pad_h)
        x1 = max(0, x - pad_w)
        x2 = min(frame.shape[1], x + w + pad_w)
        
        # Return the padded cropped face region
        return frame[y1:y2, x1:x2]
    
    return None
