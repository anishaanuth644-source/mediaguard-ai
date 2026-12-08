"""MediaGuard AI - Intelligent Digital Media Manipulation Detection Portal (Flask Backend)."""

import os
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from utils.forensic_detector import (
    analyze_metadata_risk,
    compute_edge_frequency_analysis,
    compute_error_level_analysis,
    compute_noise_consistency,
    generate_detection_result,
)
from utils.image_processor import (
    MAX_FILE_SIZE_BYTES,
    preprocess_image,
    validate_image_upload,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES


@app.route("/", methods=["GET"])
def index():
    """Render the MediaGuard AI portal homepage."""
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health_check():
    """Return service health metadata for diagnostics."""
    return jsonify(
        {
            "status": "healthy",
            "service": "MediaGuard AI",
            "engine": "Multi-Signal Forensics (ELA + Noise + Edge/FFT + EXIF)",
        }
    )


@app.errorhandler(413)
def handle_payload_too_large(_error):
    """Return structured JSON error when uploaded payload exceeds 10 MB."""
    return (
        jsonify(
            {
                "success": False,
                "error": "Uploaded file exceeds the 10 MB maximum limit.",
            }
        ),
        413,
    )


@app.route("/api/analyze", methods=["POST"])
def analyze_media():
    """Validate, preprocess, and run manipulation detection on an uploaded image."""
    uploaded_file = request.files.get("image")
    is_valid, error_message, file_bytes = validate_image_upload(uploaded_file)

    if not is_valid or file_bytes is None:
        return jsonify({"success": False, "error": error_message}), 400

    safe_name = secure_filename(uploaded_file.filename) or "uploaded_image.png"
    saved_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
    with open(saved_path, "wb") as out_file:
        out_file.write(file_bytes)

    try:
        preprocessed = preprocess_image(file_bytes, safe_name)
        ela_res = compute_error_level_analysis(
            preprocessed["rgb_pil"], preprocessed["rgb_array"]
        )
        noise_res = compute_noise_consistency(preprocessed["gray_array"])
        freq_res = compute_edge_frequency_analysis(preprocessed["gray_array"])
        meta_res = analyze_metadata_risk(
            preprocessed["exif"], preprocessed["original_format"]
        )
        result_payload = generate_detection_result(
            preprocessed, ela_res, noise_res, freq_res, meta_res
        )
        return jsonify(result_payload), 200
    except Exception as exc:
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"Internal forensic processing error: {str(exc)}",
                }
            ),
            500,
        )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
