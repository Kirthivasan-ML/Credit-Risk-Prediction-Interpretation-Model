import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

# ==========================================
# STEP 0: Synthetic Data Generation (To make code runnable)
# ==========================================
def create_synthetic_data(n_samples=1000):
    np.random.seed(42)
    data = pd.DataFrame({
        'income': np.random.normal(50000, 15000, n_samples),
        'credit_score': np.random.normal(650, 100, n_samples),
        'loan_amount': np.random.normal(15000, 5000, n_samples),
        'debt_to_income': np.random.uniform(0.1, 0.6, n_samples),
        'years_employed': np.random.exponential(5, n_samples),
        'previous_defaults': np.random.choice([0, 1, 2], n_samples, p=[0.8, 0.15, 0.05])
    })
    
    # Introduce some missing values (Task 1 requirement)
    data.loc[data.sample(frac=0.05).index, 'income'] = np.nan
    data.loc[data.sample(frac=0.05).index, 'years_employed'] = np.nan

    # Create target variable (Default = 1) with non-linear logic
    # Logic: High debt + low credit score = high risk.
    risk_score = (
        (data['debt_to_income'] * 5) + 
        (data['loan_amount'] / 20000) - 
        (data['credit_score'] / 200) - 
        (data['income'] / 100000) + 
        (data['previous_defaults'] * 2)
    )
    # Sigmoid probability
    prob = 1 / (1 + np.exp(-risk_score + 2)) # Bias adjustment
    data['default_risk'] = (prob > 0.5).astype(int)
    
    return data

# ==========================================
# STEP 1: Preprocessing (Task 1)
# ==========================================
print("--- Step 1: Data Preparation ---")
df = create_synthetic_data()
X = df.drop('default_risk', axis=1)
y = df['default_risk']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Handle Missing Values (Task 1)
imputer = SimpleImputer(strategy='median')
X_train_imputed = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns)
X_test_imputed = pd.DataFrame(imputer.transform(X_test), columns=X.columns)

# Scaling (Crucial for Logistic Regression comparison)
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_imputed), columns=X.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test_imputed), columns=X.columns)

print("Data prepared. Missing values imputed and features scaled.")

# ==========================================
# STEP 2: Model Training (Task 2)
# ==========================================
print("\n--- Step 2: Model Training ---")

# Model A: Complex Ensemble (XGBoost)
# Note: XGBoost can handle unscaled data, but we use scaled here for direct comparison consistency
xgb_model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42, use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train_scaled, y_train)

# Model B: Transparent Baseline (Logistic Regression)
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train_scaled, y_train)

print(f"XGBoost Accuracy: {accuracy_score(y_test, xgb_model.predict(X_test_scaled)):.4f}")
print(f"Logistic Regression Accuracy: {accuracy_score(y_test, lr_model.predict(X_test_scaled)):.4f}")

# ==========================================
# STEP 3: Global Feature Importance (Task 3)
# ==========================================
print("\n--- Step 3: Generating Global SHAP Summaries ---")

# Create Explainers
# TreeExplainer for XGBoost
xgb_explainer = shap.TreeExplainer(xgb_model)
xgb_shap_values = xgb_explainer.shap_values(X_test_scaled)

# LinearExplainer for Logistic Regression
# We use the training set as the masker background
masker = shap.maskers.Independent(data=X_train_scaled)
lr_explainer = shap.LinearExplainer(lr_model, masker=masker)
lr_shap_values = lr_explainer.shap_values(X_test_scaled)

# Plotting (These will display if running in a notebook/IDE with plot support)
plt.figure()
plt.title("Global Feature Importance: XGBoost (Complex)")
shap.summary_plot(xgb_shap_values, X_test_scaled, show=False)
plt.show()

plt.figure()
plt.title("Global Feature Importance: Logistic Regression (Simple)")
shap.summary_plot(lr_shap_values, X_test_scaled, show=False)
plt.show()

# ==========================================
# STEP 4: Individual Case Selection & Force Plots (Task 4)
# ==========================================
print("\n--- Step 4: Individual Case Explanations ---")

# Get probabilities to find specific cases
xgb_probs = xgb_model.predict_proba(X_test_scaled)[:, 1]

# 1. Predicted Default (High Risk) - Max probability
high_risk_idx = np.argmax(xgb_probs)

# 2. Predicted Safe (Low Risk) - Min probability
low_risk_idx = np.argmin(xgb_probs)

# 3. Borderline Case - Closest to 0.5
borderline_idx = (np.abs(xgb_probs - 0.5)).argmin()

indices = {'High Risk (Default)': high_risk_idx, 'Safe (Non-Default)': low_risk_idx, 'Borderline': borderline_idx}

for label, idx in indices.items():
    print(f"\nAnalyzing Case: {label}")
    print(f"Model Prediction Probability: {xgb_probs[idx]:.4f}")
    print(f"Actual Feature Values:\n{X_test_imputed.iloc[idx]}")
    
    # We use waterfall plots here as they are the static equivalent of force plots
    # and easier to render in a script execution context.
    # They show exactly how each feature pushed the prediction from the base value.
    plt.figure()
    shap.plots.waterfall(
        shap.Explanation(values=xgb_shap_values[idx], 
                         base_values=xgb_explainer.expected_value, 
                         data=X_test_scaled.iloc[idx], 
                         feature_names=X_test_scaled.columns),
        show=False
    )
    plt.title(f"SHAP Explanation: {label}")
    plt.show()

print("\nProcess Complete. Please review the plots and the textual analysis below.")