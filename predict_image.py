import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --- 1. LOAD THE SAVED MODEL ---
# Load the model you saved after training
model = tf.keras.models.load_model('cow_breed_classifier.keras')

# --- 2. DEFINE THE CLASS LABELS ---
# IMPORTANT: Replace this with the actual output from your `train_set.class_indices`



# The correct class labels for your model
class_labels = {
    0: 'Amritmahal',
    1: 'Deoni',
    2: 'Gir',
    3: 'Hallikar',
    4: 'Hariana',
    5: 'Kangayam',
    6: 'Kankrej',
    7: 'Khillari',
    8: 'Ongole',
    9: 'Red_Sindhi',
    10: 'Sahiwal',
    11: 'Tharparkar'
}

def predict_cow_breed(image_path):
    """
    This function takes an image path, preprocesses it, and predicts the cow breed.
    """
    # --- 3. LOAD & PREPROCESS THE IMAGE ---
    # Load the image with the required size
    img = image.load_img(image_path, target_size=(224, 224))
    
    # Convert the image to a numpy array
    img_array = image.img_to_array(img)
    
    # Expand dimensions to create a "batch" of 1
    img_batch = np.expand_dims(img_array, axis=0)
    
    # Preprocess the image for the MobileNetV2 model
    img_preprocessed = preprocess_input(img_batch)
    
    # --- 4. MAKE PREDICTION ---
    prediction_probs = model.predict(img_preprocessed)
    
    # Get the class with the highest probability
    predicted_class_index = np.argmax(prediction_probs[0])
    
    # Get the corresponding breed name
    predicted_breed = class_labels[predicted_class_index]
    confidence = np.max(prediction_probs[0]) * 100
    
    return predicted_breed, confidence

# --- 5. USE THE FUNCTION ---
if __name__ == '__main__':
    # Replace with the path to the cow image you want to test
    image_to_predict = '/Users/satvikkesarwani/Downloads/sahh.jpeg' 
    
    try:
        breed, confidence = predict_cow_breed(image_to_predict)
        print(f"Predicted Breed: {breed}")
        print(f"Confidence: {confidence:.2f}%")
        
    except FileNotFoundError:
        print(f"Error: The file '{image_to_predict}' was not found.")
    except Exception as e:
        print(f"An error occurred: {e}")