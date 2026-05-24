import os
import re
import cv2
import numpy as np
import logging
import random  # Added for auto random color selection
import string   # Added for random string generation
from datetime import datetime
from flask import Flask, request, jsonify, make_response, send_from_directory, abort
from flask_cors import CORS
from werkzeug.utils import secure_filename
from PIL import Image
from rembg import remove
from esrgan_upscaler import ESRGANUpscaler

# -------------------------------
# Configuration
# -------------------------------
BASE_DIR = os.getcwd()
# UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")
MODEL_PATH = os.path.join(BASE_DIR, "esrgan_x4.onnx")
LOG_LEVEL = logging.DEBUG

# os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# -------------------------------
# Logging Setup
# -------------------------------
logging.basicConfig(
    format='%(asctime)s : %(levelname)s : %(message)s',
    level=LOG_LEVEL,
    handlers=[
        logging.FileHandler('image_processor.log'),
        logging.StreamHandler()
    ]
)

# -------------------------------
# Flask App Setup
# -------------------------------
app = Flask(__name__)
CORS(app)
# app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER

# Initialize ESRGAN upscaler
upscaler = ESRGANUpscaler(model_path=MODEL_PATH)

# -------------------------------
# Error Handlers
# -------------------------------
@app.errorhandler(400)
def bad_request(error):
    return make_response(jsonify({'status': 'error', 'message': 'Bad request', 'details': str(error)}), 400)

@app.errorhandler(500)
def internal_error(error):
    return make_response(jsonify({'status': 'error', 'message': 'Internal server error', 'details': str(error)}), 500)

# -------------------------------
# Helper Functions
# -------------------------------
def validate_image(file_stream):
    """Basic image validation"""
    try:
        Image.open(file_stream).verify()
        file_stream.seek(0)
        return True
    except Exception as e:
        app.logger.error(f"Invalid image file: {str(e)}")
        return False

def generate_random_string(length=12):
    """Generates a random string of letters and digits of given length."""
    return ''.join(random.choices(string.ascii_letters + string.digits, k=length))

# -------------------------------
# API Endpoints
# -------------------------------
@app.route("/bg_removing", methods=["POST"])
def bg_removing():
    """Endpoint for background removal with upscaling"""
    if 'images' not in request.files:
        return jsonify({"error": "No images provided"}), 400
    
    files = request.files.getlist('images')
    if not files or any(f.filename == '' for f in files):
        return jsonify({"error": "Empty file list"}), 400

    results = []
    
    for file in files:
        if not validate_image(file.stream):
            continue
            
        try:
            # Secure file handling
            filename = secure_filename(file.filename)
            orig_ext = os.path.splitext(filename)[1].lower()
            if orig_ext not in ['.jpg', '.jpeg', '.png', '.heic', '.webp']:
                raise ValueError("Unsupported file format")

            # Check if the input filename already contains a 12-char prefix
            # (whether or not it already includes _bgrem)
            prefix = None
            if len(filename) >= 12:
                # Extract the first 12 alphanumeric characters from the filename
                match_prefix = re.match(r'^([A-Za-z0-9]{12})', filename)
                if match_prefix:
                    prefix = match_prefix.group(1)
            
            # If a prefix exists, form the expected output name for bg removed image
            pattern_bgrem = re.compile(r'^([A-Za-z0-9]{12})(_bgrem|_bg([A-Fa-f0-9]{6})_bgrep)\.(png|jpg|jpeg|webp)$')
            match = pattern_bgrem.match(filename)
            if prefix and match:
                expected_name = f"{prefix}_bgrem.webp"
                if os.path.exists(os.path.join(OUTPUT_FOLDER, expected_name)):
                    results.append({
                        'output': expected_name,
                    })
                    continue

            # Read and process image
            img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
            upscaled = upscaler.upscale(img)
            
            # Background removal
            pil_image = Image.fromarray(cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB))
            processed = remove(pil_image)

            # Save result: if a prefix was extracted, use it; otherwise, generate a new one.
            if not prefix:
                prefix = generate_random_string(12)
            name = f"{prefix}_bgrem.webp"
            output_path = os.path.join(OUTPUT_FOLDER, name)
            processed.save(output_path, 'WEBP', quality=98)
            
            results.append({
                'output': name,
            })

        except Exception as e:
            app.logger.error(f"Processing failed for {filename}: {str(e)}")
            continue

    return jsonify({'status': 'complete', 'results': results})

@app.route("/bg_replacing", methods=["POST"])
def bg_replacing():
    """Endpoint for background replacement with optional auto color selection"""
    if 'images' not in request.files:
        return jsonify({"error": "Missing images"}), 400

    files = request.files.getlist('images')
    
    # Get the 'auto' parameter (defaults to false)
    auto_str = request.form.get('auto', 'false').lower()
    auto = True if auto_str == 'true' else False

    # If auto is False, require the 'colors' form parameter
    if not auto:
        if 'colors' not in request.form:
            return jsonify({"error": "Missing colors"}), 400
        colors = [c.strip() for c in request.form['colors'].split(',') if c.strip()]
        if len(colors) != len(files):
            return jsonify({"error": "Color/image count mismatch"}), 400
    else:
        # Predefined color list for auto selection
        predefined_colors = [
            {"hex": color} for color in [
                '#FFFFFF', '#F5F5F5', '#FFF8E1', '#FBE4E8', '#E8F6F3', '#E0F0FF',
                '#F0E6FF', '#7D2027', '#4BBFBF', '#FFDA44', '#252525', '#FF6B6B'
            ]
        ]
    
    results = []
    
    for idx, file in enumerate(files):
        if not validate_image(file.stream):
            continue
            
        try:
            # Read and validate image
            filename = secure_filename(file.filename)
            image = Image.open(file.stream).convert('RGBA')
            
            # Determine the background color based on the auto flag
            if auto:
                # Randomly select from the predefined list
                color = random.choice(predefined_colors)['hex']
            else:
                color = colors[idx]

            # Normalize color by removing '#' if present and converting to lowercase
            norm_color = color.lstrip('#').lower()

            # Check if the input filename already has a 12-char prefix (e.g., from a bg removed file)
            prefix = None
            pattern_bgrem = re.compile(r'^([A-Za-z0-9]{12})_bgrem\.(png|jpg|jpeg|webp)$')
            match_bgrem = pattern_bgrem.match(filename)
            if match_bgrem:
                prefix = match_bgrem.group(1)
            else:
                prefix = generate_random_string(12)

            # Expected output filename based on the prefix and background color
            expected_name = f"{prefix}_bg{norm_color}_bgrep.webp"
            if os.path.exists(os.path.join(OUTPUT_FOLDER, expected_name)):
                results.append({'background': color, 'output': expected_name})
                continue

            # Create new background and composite image
            bg = Image.new('RGBA', image.size, color)
            composite = Image.alpha_composite(bg, image)

            # Save result with the chosen prefix so that it is related to its bg removed version
            name = f"{prefix}_bg{norm_color}_bgrep.webp"
            output_path = os.path.join(OUTPUT_FOLDER, name)
            composite.save(output_path, 'WEBP', quality=99)

            results.append({'background': color, 'output': name})

        except Exception as e:
            app.logger.error(f"Background replacement failed for {filename}: {str(e)}")
            continue

    return jsonify({'status': 'complete', 'results': results})

# New endpoint to serve images
@app.route("/serve-image/<string:image_name>")
def serve_image(image_name):
    """Endpoint to serve images from the output folder"""
    file_path = os.path.join(app.config["OUTPUT_FOLDER"], image_name)
    if not os.path.exists(file_path):
        return abort(404, description="Image not found")
    return send_from_directory(app.config["OUTPUT_FOLDER"], image_name)
# -------------------------------
# Main Execution
# -------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
