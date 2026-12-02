import os
import socket
from flask import Flask, request, jsonify
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

X, y = load_iris(return_X_y=True)
model = LogisticRegression(max_iter=200).fit(X, y)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "pod": socket.gethostname()}), 200

@app.route("/invocations", methods=["POST"])
def invocations():
    data = request.get_json(force=True)
    inputs = np.array(data.get("inputs", []), dtype=float)
    preds = model.predict(inputs).tolist()
    return jsonify({
        "predictions": preds,
        "served_by": socket.gethostname(),
        "model_stage": os.getenv("MODEL_STAGE", "Production"),
    }), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)
