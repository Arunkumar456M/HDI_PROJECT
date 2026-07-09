"""
Epic 8: Building the Flask Web Application
--------------------------------------------
A Flask app that loads the trained model + scaler + label encoder
and lets a user enter a country's four HDI indicators to get a
predicted HDI development tier (Very High / High / Medium / Low),
along with model confidence and where each indicator sits on the
global range seen during training.
"""

import pickle
import os

import numpy as np
import pandas as pd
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

# Metadata used to render the "instrument console": which HDI dimension
# each indicator belongs to, its global range (from the training data),
# and display formatting.
FEATURE_META = {
    "Life_Expectancy": {
        "label": "Life Expectancy at Birth",
        "unit": "years",
        "dimension": "Health",
        "min": 40.0,
        "max": 85.0,
        "step": "0.1",
        "placeholder": "e.g. 72.5",
    },
    "Mean_Years_Schooling": {
        "label": "Mean Years of Schooling",
        "unit": "years",
        "dimension": "Education",
        "min": 0.0,
        "max": 15.0,
        "step": "0.1",
        "placeholder": "e.g. 8.2",
    },
    "Expected_Years_Schooling": {
        "label": "Expected Years of Schooling",
        "unit": "years",
        "dimension": "Education",
        "min": 0.0,
        "max": 18.0,
        "step": "0.1",
        "placeholder": "e.g. 13.0",
    },
    "GNI_per_Capita": {
        "label": "GNI per Capita",
        "unit": "PPP $",
        "dimension": "Income",
        "min": 300.0,
        "max": 70000.0,
        "step": "10",
        "placeholder": "e.g. 15000",
    },
}

# Order the tiers run in on the development scale, low to high.
CATEGORY_ORDER = ["Low", "Medium", "High", "Very High"]

CATEGORY_INFO = {
    "Very High": "Among the most developed nations — strong outcomes across health, education, and income.",
    "High": "Well-developed, with room to grow in one or more dimensions.",
    "Medium": "Developing nation with moderate outcomes; targeted investment could raise HDI significantly.",
    "Low": "Faces significant developmental challenges; needs focused intervention in health, education, and/or income.",
}

# Relative weight each indicator carries in the trained model, used to
# render the "signal strength" panel. Derived from model.feature_importances_.
FEATURE_IMPORTANCE = {
    "Life_Expectancy": 0.2574,
    "Mean_Years_Schooling": 0.2032,
    "Expected_Years_Schooling": 0.2127,
    "GNI_per_Capita": 0.3267,
}


def clamp(value, low, high):
    return max(low, min(high, value))


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    description = None
    confidence = None
    gauge_position = None
    tier_index = None
    error = None
    form_values = {f: "" for f in FEATURES}

    if request.method == "POST":
        try:
            values = [float(request.form[f]) for f in FEATURES]
            form_values = dict(zip(FEATURES, values))

            X = pd.DataFrame([values], columns=FEATURES)
            X_scaled = scaler.transform(X)
            pred_encoded = model.predict(X_scaled)[0]
            prediction = label_encoder.inverse_transform([pred_encoded])[0]
            description = CATEGORY_INFO.get(prediction, "")

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_scaled)[0]
                confidence = round(float(np.max(proba)) * 100, 1)

            if prediction in CATEGORY_ORDER:
                tier_index = CATEGORY_ORDER.index(prediction)
                # Position the needle in the middle of the predicted tier's
                # zone on a 0-100 scale split into 4 equal segments.
                segment = 100 / len(CATEGORY_ORDER)
                gauge_position = round(segment * tier_index + segment / 2, 1)

        except (ValueError, KeyError):
            error = "Please enter valid numeric values for all fields."

    # Compute each indicator's position along its global range (0-100%)
    # so the console can show a country's standing at a glance.
    indicator_positions = {}
    for f in FEATURES:
        meta = FEATURE_META[f]
        raw = form_values.get(f, "")
        if raw == "" or raw is None:
            indicator_positions[f] = None
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            indicator_positions[f] = None
            continue
        pct = (v - meta["min"]) / (meta["max"] - meta["min"]) * 100
        indicator_positions[f] = round(clamp(pct, 0, 100), 1)

    return render_template(
        "index.html",
        features=FEATURES,
        feature_meta=FEATURE_META,
        form_values=form_values,
        indicator_positions=indicator_positions,
        feature_importance=FEATURE_IMPORTANCE,
        category_order=CATEGORY_ORDER,
        prediction=prediction,
        description=description,
        confidence=confidence,
        gauge_position=gauge_position,
        tier_index=tier_index,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)
