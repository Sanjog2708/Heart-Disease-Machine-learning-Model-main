# 📦 Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 📥 Load dataset
df = pd.read_csv("Heart_disease_cleveland_new.csv")

# 🎯 Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

# 🧪 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 📏 Feature Scaling (Required for some models)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 🎯 Initialize individual models
logistic_model = LogisticRegression(max_iter=1000, random_state=42)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
knn_model = KNeighborsClassifier(n_neighbors=10)
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

# 🧠 Train individual models
logistic_model.fit(X_train_scaled, y_train)
rf_model.fit(X_train_scaled, y_train)
knn_model.fit(X_train_scaled, y_train)
xgb_model.fit(X_train, y_train)  # XGBoost doesn't require scaling

# 🤝 Create VotingClassifier (Soft Voting)
voting_model = VotingClassifier(estimators=[
    ('lr', logistic_model),
    ('rf', rf_model),
    ('knn', knn_model),
    ('xgb', xgb_model)
], voting='soft')

# 🧠 Train VotingClassifier
voting_model.fit(X_train_scaled, y_train)

# 📊 Evaluate the VotingClassifier
y_pred_voting = voting_model.predict(X_test_scaled)
print("✅ VotingClassifier Accuracy:", accuracy_score(y_test, y_pred_voting))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_voting))
print("Classification Report:\n", classification_report(y_test, y_pred_voting))

# 🔍 Prediction function for VotingClassifier
def predict_voting_heart_disease(input_data):
    """
    Predicts heart disease using VotingClassifier.
    input_data: list of 13 features.
    """
    input_df = pd.DataFrame([input_data], columns=X.columns)
    input_scaled = scaler.transform(input_df)
    prediction = voting_model.predict(input_scaled)[0]
    return "Heart Disease Detected" if prediction == 1 else "No Heart Disease"

test_input = [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]
print("🔎 VotingClassifier Prediction on test input:", predict_voting_heart_disease(test_input))


import joblib

joblib.dump(voting_model, 'voting_model.pkl')  # Saves model
joblib.dump(scaler, 'scaler.pkl')              # Saves scaler
