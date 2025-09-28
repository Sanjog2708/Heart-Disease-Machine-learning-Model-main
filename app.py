from flask import Flask, request, jsonify
import joblib
import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer

app = Flask(__name__)

# Load model and scaler
model = joblib.load('voting_model.pkl')
scaler = joblib.load('scaler.pkl')

# Feature names (replace these with your actual dataset columns)
feature_names = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", 
    "restecg", "thalach", "exang", "oldpeak", "slope", 
    "ca", "thal"
]

# --- SHAP Setup ---
explainer_shap = shap.TreeExplainer(model.named_estimators_['xgb'])

# --- LIME Setup (optional, not used for factors now) ---
lime_explainer = LimeTabularExplainer(
    training_data=scaler.transform(np.random.rand(100, 13)), 
    feature_names=feature_names,
    class_names=['No Heart Disease', 'Heart Disease'],
    mode='classification'
)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    # Expecting a list of 13 values
    features = data.get('features')
    if not features or len(features) != 13:
        return jsonify({'error': 'Invalid input. Expecting 13 features.'}), 400

    # Preprocess input
    input_array = np.array([features])
    input_scaled = scaler.transform(input_array)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    result = "Heart Disease Detected" if prediction == 1 else "No Heart Disease"

    factors = {}

    if prediction == 1:
        # --- SHAP explanation ---
        shap_values = explainer_shap.shap_values(input_array)
        shap_contrib = {feature_names[i]: float(val) for i, val in enumerate(shap_values[0])}

        # ✅ Keep only positive contributions (risk factors)
        factors = {k: v for k, v in shap_contrib.items() if v > 0}

    return jsonify({
        "prediction": result,
        "factors": factors
    })

if __name__ == '__main__':
    app.run(debug=True)
