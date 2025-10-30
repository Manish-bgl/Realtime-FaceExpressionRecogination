import cv2
import numpy as np
from keras.models import model_from_json

# ------------------- Load Model -------------------
print("🔹 Loading model...")
with open("face_expression_model.json", "r") as json_file:
    model_json = json_file.read()

model = model_from_json(model_json)
model.load_weights("face_expression_model.h5")   # ✅ fixed filename
print("✅ Model loaded successfully!")

# ------------------- Load Haar Cascade -------------------
haar_file = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(haar_file)

# ------------------- Feature Extraction Function -------------------
def extract_features(image):
    """Preprocess the face image for model prediction."""
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 1)
    feature = feature.astype('float32') / 255.0
    return feature

# ------------------- Emotion Labels -------------------
labels = {
    0: 'Angry',
    1: 'Disgust',
    2: 'Fear',
    3: 'Happy',
    4: 'Neutral',
    5: 'Sad',
    6: 'Surprise'
}

# ------------------- Start Webcam -------------------
print("🎥 Starting webcam...")
webcam = cv2.VideoCapture(0)

if not webcam.isOpened():
    print("❌ Error: Could not open webcam.")
    exit()

# ------------------- Live Detection Loop -------------------
while True:
    ret, frame = webcam.read()
    if not ret:
        print("⚠️ Failed to capture frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (48, 48))

        img = extract_features(face_img)
        pred = model.predict(img)
        pred_label = labels[pred.argmax()]

        # Draw rectangle and emotion label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, pred_label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.9, (0, 0, 255), 2)

    cv2.imshow("Real-Time Emotion Detection", frame)

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

webcam.release()
cv2.destroyAllWindows()
print("👋 Webcam closed.")
