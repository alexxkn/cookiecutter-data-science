import json
import logging
from datetime import datetime, timezone
from flask import Flask, jsonify, request
from model_handler import load_model, predict_default


app = Flask(__name__)

logging.basicConfig(level=logging.INFO)


@app.route("/health", methods=["GET"])
def health():
    artifact = load_model()

    return jsonify({
        "status": "healthy",
        "model_version": artifact["model_version"]
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    started_at = datetime.now(timezone.utc).isoformat()

    try:
        input_data = request.get_json()

        if not isinstance(input_data, dict):
            return jsonify({
                "error": "Request body must be a JSON object"
            }), 400

        result = predict_default(input_data)

        log_record = {
            "timestamp": started_at,
            "endpoint": "/predict",
            "status": "success",
            "model_version": result["model_version"],
            "prediction": result["prediction"],
            "probability": result["probability"]
        }

        logging.info(json.dumps(log_record, ensure_ascii=False))

        return jsonify(result), 200

    except Exception as error:
        log_record = {
            "timestamp": started_at,
            "endpoint": "/predict",
            "status": "error",
            "error": str(error)
        }

        logging.error(json.dumps(log_record, ensure_ascii=False))

        return jsonify({
            "error": str(error)
        }), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
