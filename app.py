from flask import Flask, render_template, request, jsonify
import os
import base64
from utils import predict_from_file, predict_from_image_data

app = Flask(__name__)

# --- Configuration ---
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# --- Routes ---

@app.route("/")
def index():
    """Renders the homepage."""
    return render_template("index.html")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    """Handles image uploads and returns a JSON response."""
    if request.method == "POST":
        if 'file' not in request.files:
            return jsonify({"error": "No file part"}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({"error": "No selected file"}), 400

        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
            breed, acc = predict_from_file(filepath)
            return jsonify({"breed": breed, "accuracy": acc})

    return render_template("upload.html")


@app.route("/camera", methods=["GET", "POST"])
def camera():
    """Receives a captured frame from the browser and returns a JSON prediction."""
    if request.method == "POST":
        # Get the base64 encoded image data from the JSON request
        image_data_url = request.get_json().get('frame')
        
        if not image_data_url:
            return jsonify({"error": "No frame data received"}), 400

        try:
            # The browser sends a Data URL: "data:image/jpeg;base64,...."
            # We need to strip the header and decode the base64 part
            header, encoded = image_data_url.split(",", 1)
            image_bytes = base64.b64decode(encoded)

            # Get the prediction from your utility function
            breed, acc = predict_from_image_data(image_bytes)
            
            if breed is None:
                return jsonify({"error": "Prediction failed on server"}), 500
                
            return jsonify({"breed": breed, "accuracy": acc})

        except Exception as e:
            print(f"Error processing camera frame: {e}")
            return jsonify({"error": "Invalid image data"}), 400

    # For GET requests, just render the page
    return render_template("camera.html")

# --- Run the App ---
if __name__ == "__main__":
    app.run(debug=True)

