import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import time

# --- 1. LOAD MODEL AND CLASS LABELS ---
try:
    model = tf.keras.models.load_model('cow_breed_classifier.keras')
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please ensure 'cow_breed_classifier.keras' is in the same folder.")
    exit()

# The correct class labels for your model
class_labels = {
    0: 'Amritmahal', 1: 'Deoni', 2: 'Gir', 3: 'Hallikar', 4: 'Hariana',
    5: 'Kangayam', 6: 'Kankrej', 7: 'Khillari', 8: 'Ongole', 9: 'Red_Sindhi',
    10: 'Sahiwal', 11: 'Tharparkar'
}

# --- 2. CONFIGURATION AND INITIALIZATION ---
CONFIDENCE_THRESHOLD = 60.0  # Only show predictions with confidence > 60%
PREDICTION_INTERVAL = 15     # Run prediction every 15 frames
frame_counter = 0
last_prediction = "Initializing..."
last_confidence = 0.0

# Initialize Camera
cap = cv2.VideoCapture(0) # 0 is the default camera
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

print("Camera started. Press 'Q' to quit.")

# --- 3. REAL-TIME PREDICTION LOOP ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Can't receive frame. Exiting ...")
        break

    frame_counter += 1

    # --- 4. RUN PREDICTION PERIODICALLY (EFFICIENT) ---
    if frame_counter % PREDICTION_INTERVAL == 0:
        # Preprocess the frame for the model
        img_resized = cv2.resize(frame, (224, 224))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_batch = np.expand_dims(img_rgb, axis=0)
        img_preprocessed = preprocess_input(img_batch.astype(np.float32))

        # Make prediction
        prediction_probs = model.predict(img_preprocessed, verbose=0) # verbose=0 for cleaner output
        confidence = np.max(prediction_probs[0]) * 100

        # Update prediction only if confidence is high enough
        if confidence >= CONFIDENCE_THRESHOLD:
            predicted_class_index = np.argmax(prediction_probs[0])
            last_prediction = class_labels[predicted_class_index]
            last_confidence = confidence
        else:
            # If confidence is too low, show "Unknown"
            last_prediction = "Unknown"
            last_confidence = confidence

    # --- 5. DISPLAY THE RESULT ON THE FRAME (IMPROVED VISIBILITY) ---
    # Prepare the text to display
    display_text = f"{last_prediction} ({last_confidence:.2f}%)"

    # Get text size to draw a background rectangle
    (text_width, text_height), baseline = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)

    # Draw a black rectangle as a background for the text
    cv2.rectangle(frame, (10, 10), (10 + text_width, 10 + text_height + baseline), (0, 0, 0), -1)

    # Put white text on the black rectangle
    cv2.putText(frame, display_text, (10, 10 + text_height), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

    # Display the resulting frame
    cv2.imshow('Cow Breed Detection - Press Q to Quit', frame)

    # --- 6. EXIT CONDITION ---
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 7. CLEANUP ---
print("Closing camera.")
cap.release()
cv2.destroyAllWindows()
