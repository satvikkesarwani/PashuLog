import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import io

# --- 1. LOAD THE MODEL AND DEFINE CLASS LABELS ---
# This loads the model once when the application starts.
model = tf.keras.models.load_model('cow_breed_classifier.keras')
class_names = [
    'Amritmahal', 'Deoni', 'Gir', 'Hallikar', 'Hariana', 'Kangayam',
    'Kankrej', 'Khillari', 'Ongole', 'Red_Sindhi', 'Sahiwal', 'Tharparkar'
]

# --- 2. PREDICTION FUNCTION FOR UPLOADED FILES ---
def predict_from_file(file_path):
    """
    Predicts the cow breed from an image file path.
    """
    try:
        img = image.load_img(file_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_batch = np.expand_dims(img_array, axis=0)
        img_preprocessed = preprocess_input(img_batch)
        # Use verbose=0 to prevent prediction progress bars in the console
        prediction_probs = model.predict(img_preprocessed, verbose=0)
        predicted_class_index = np.argmax(prediction_probs[0])
        predicted_breed = class_names[predicted_class_index]
        confidence = np.max(prediction_probs[0]) * 100
        # --- FIX IS HERE: Convert NumPy float32 to standard Python float ---
        return predicted_breed, float(confidence)
    except Exception as e:
        print(f"Error in predict_from_file: {e}")
        return "Error processing image", 0.0

# --- 3. PREDICTION FUNCTION FOR CAMERA DATA ---
def predict_from_image_data(image_bytes):
    """
    Predicts the cow breed from image data in bytes (sent from the browser).
    """
    try:
        img = image.load_img(io.BytesIO(image_bytes), target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_batch = np.expand_dims(img_array, axis=0)
        img_preprocessed = preprocess_input(img_batch)
        # Use verbose=0 for a cleaner console output
        prediction_probs = model.predict(img_preprocessed, verbose=0)
        predicted_class_index = np.argmax(prediction_probs[0])
        predicted_breed = class_names[predicted_class_index]
        confidence = np.max(prediction_probs[0]) * 100
        # --- FIX IS HERE: Convert NumPy float32 to standard Python float ---
        return predicted_breed, float(confidence)
    except Exception as e:
        print(f"Error in predict_from_image_data: {e}")
        return None, 0.0

