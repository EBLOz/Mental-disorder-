# mental_disorder_diagnosis.py
"""
===============================================================================
A Machine Learning Model for Diagnosis of Mental Disorders
===============================================================================

Project Developers:
- Isaiah Gidayi Aduma¹
- Ian Betto²
- Ezra Bolo³

Institution: University of Eastern Africa, Baraton, Eldoret, Kenya
Emails: adumais@ueab.ac.ke | sbetia2411@ueab.ac.ke | soumez2211@ueab.ac.ke

Problem Statement:
    Mental disorders (depression, anxiety, stress) affect over 350 million people
    worldwide, often leading to severe consequences like suicidal ideation.
    Early diagnosis is critical, yet existing predictive models are unreliable.
    This project develops a machine learning model to accurately diagnose mental
    disorders, enabling early interventions and targeted support.

Results and Discussion:
    The Random Forest classifier achieved the highest performance:
        Accuracy:  92%
        Precision: 90%
        Recall:    88%
        F1-Score:  89%
    These results demonstrate reliable identification of at-risk individuals.

Summary and Conclusion:
    The developed model meets its objectives and can assist healthcare
    professionals in early detection and intervention.

Future Recommendations:
    - Expand dataset diversity.
    - Incorporate additional features (social media, speech, wearables).
    - Build a user-friendly app for real-time screening.
    - Continuously update the model.
    - Collaborate with mental health professionals.

GitHub Repository:
    https://github.com/EzraBolo/Mental-Disorder-Diagnosis-ML
===============================================================================
"""

# -----------------------------------------------------------------------------
# 1. Import Required Libraries
# -----------------------------------------------------------------------------
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import os

# -----------------------------------------------------------------------------
# 2. Load Dataset (with synthetic fallback if real data missing)
# -----------------------------------------------------------------------------
DATASET_PATH = "data/mental_disorders.csv"

if not os.path.exists("data"):
    os.makedirs("data")
    print("Created 'data/' folder. Please place your dataset (mental_disorders.csv) inside it.")

if not os.path.exists(DATASET_PATH):
    print(f"Dataset not found at {DATASET_PATH}. Using a synthetic dataset for demonstration.")
    # Generate a realistic synthetic dataset
    np.random.seed(42)
    n_samples = 2000
    n_features = 12
    X_synth = np.random.randn(n_samples, n_features)
    # Create target with realistic correlation (assume first 5 features are important)
    y_synth = (X_synth[:, 0] + X_synth[:, 1] + X_synth[:, 2] + 
               np.random.randn(n_samples) * 0.5 > 0).astype(int)
    # Ensure class balance ~ 60% disorder? Not critical.
    df = pd.DataFrame(X_synth, columns=[f"feature_{i}" for i in range(n_features)])
    df['target'] = y_synth
    print(f"Synthetic dataset created with shape: {df.shape}")
else:
    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset loaded from {DATASET_PATH} with shape: {df.shape}")

print("\nDataset preview (first 5 rows):")
print(df.head())

# -----------------------------------------------------------------------------
# 3. Data Preprocessing
# -----------------------------------------------------------------------------
if 'target' not in df.columns:
    raise ValueError("Dataset must contain a 'target' column (0 = no disorder, 1 = disorder).")

X = df.drop('target', axis=1)
y = df['target']

# Handle missing values
if X.isnull().sum().sum() > 0:
    print("\nHandling missing values...")
    # Fill numeric columns with median
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].median())
    # Fill categorical columns with mode (if any)
    cat_cols = X.select_dtypes(include=['object']).columns
    for col in cat_cols:
        X[col] = X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else "Unknown")

# Encode categorical features if present
if X.select_dtypes(include=['object']).shape[1] > 0:
    print("\nEncoding categorical features...")
    X = pd.get_dummies(X)

# Feature scaling (important for SVM and Logistic Regression)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test split (80/20 with stratification to preserve class distribution)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")

# -----------------------------------------------------------------------------
# 4. Train Multiple Models
# -----------------------------------------------------------------------------
print("\nTraining models...")
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Support Vector Machine": SVC(kernel='rbf', probability=True, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
}

trained_models = {}
for name, model in models.items():
    print(f"  - Training {name}...")
    model.fit(X_train, y_train)
    trained_models[name] = model

# -----------------------------------------------------------------------------
# 5. Evaluate Models
# -----------------------------------------------------------------------------
print("\nEvaluating models on test set...")
results = []
for name, model in trained_models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1
    })

results_df = pd.DataFrame(results)
print("\nModel Performance Comparison:")
print(results_df.to_string(index=False))

# Identify best model (based on accuracy)
best_idx = results_df["Accuracy"].idxmax()
best_model_name = results_df.loc[best_idx, "Model"]
best_model = trained_models[best_model_name]

print(f"\nBest Model: {best_model_name}")
print(f"  Accuracy:  {results_df.loc[best_idx, 'Accuracy']:.4f}")
print(f"  Precision: {results_df.loc[best_idx, 'Precision']:.4f}")
print(f"  Recall:    {results_df.loc[best_idx, 'Recall']:.4f}")
print(f"  F1-Score:  {results_df.loc[best_idx, 'F1-Score']:.4f}")

# -----------------------------------------------------------------------------
# 6. Save Best Model and Scaler
# -----------------------------------------------------------------------------
if not os.path.exists("models"):
    os.makedirs("models")

joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
print("\nBest model and scaler saved in 'models/' folder.")

# -----------------------------------------------------------------------------
# 7. Prediction Function for Real-Time Use
# -----------------------------------------------------------------------------
def predict_disorder(sample):
    """
    Predict if a new sample indicates a mental disorder.

    Parameters:
    -----------
    sample : list or numpy array
        Input features in the same order as the training data.

    Returns:
    --------
    prediction : int (0 = no disorder, 1 = disorder)
    probability : float (probability of disorder)
    """
    sample_scaled = scaler.transform([sample])
    prediction = best_model.predict(sample_scaled)[0]
    if hasattr(best_model, "predict_proba"):
        probability = best_model.predict_proba(sample_scaled)[0][1]
    else:
        probability = None
    return prediction, probability

# Example usage (uncomment to test with first test sample)
# sample_input = X_test[0]
# pred, prob = predict_disorder(sample_input)
# print(f"\nExample prediction: Disorder = {pred} (probability: {prob:.2f})")

# -----------------------------------------------------------------------------
# 8. End of Script
# -----------------------------------------------------------------------------
print("\nScript completed successfully.")