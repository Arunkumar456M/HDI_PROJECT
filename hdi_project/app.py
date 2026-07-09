"""
Epic 8: Building the Flask Web Application
--------------------------------------------
A simple Flask app that loads the trained model + scaler + label encoder
and lets a user enter the four HDI indicators to get a predicted
HDI category (Very High / High / Medium / Low).
"""

import pickle
import os

import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

with open(os.path.join(MODEL_DIR, "hdi_model.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
    label_encoder = pickle.load(f)
with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)

FEATURES = [
    "Life_Expectancy",
    "Mean_Years_Schooling",
    "Expected_Years_Schooling",
    "GNI_per_Capita",
]

# A little description shown alongside each predicted category
CATEGORY_INFO = {
    "Very High": "Among the most developed nations — strong outcomes across health, education, and income.",
    "High": "Well-developed, with room to grow in one or more dimensions.",
    "Medium": "Developing nation with moderate outcomes; targeted investment could raise HDI significantly.",
    "Low": "Faces significant developmental challenges; needs focused intervention in health, education, and/or income.",
}


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    description = None
    form_values = {f: "" for f in FEATURES}

    if request.method == "POST":
        try:
            values = [float(request.form[f]) for f in FEATURES]
            form_values = dict(zip(FEATURES, values))

            X = np.array(values).reshape(1, -1)
            X_scaled = scaler.transform(X)
            pred_encoded = model.predict(X_scaled)[0]
            prediction = label_encoder.inverse_transform([pred_encoded])[0]
            description = CATEGORY_INFO.get(prediction, "")
        except (ValueError, KeyError):
            prediction = "Error"
            description = "Please enter valid numeric values for all fields."

    return render_template(
        "index.html",
        prediction=prediction,
        description=description,
        form_values=form_values,
    )


if __name__ == "__main__":
    app.run(debug=True)
