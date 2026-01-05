import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

def run_training():
    print("\n--- [2/3] Starting Model Training... ---")
    df = pd.read_csv('preprocessed_crop_data.csv')

    # --- Part A: Crop Classifier ---
    X_cls = df.drop(['crop', 'estimated_yield_kg_per_ha'], axis=1)
    y_cls = df['crop']
    X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls)
    
    # Using a fast, balanced model
    model_cls = RandomForestClassifier(random_state=42, class_weight='balanced', n_estimators=100)
    model_cls.fit(X_train_cls, y_train_cls)
    print(f"Classifier trained. Accuracy: {accuracy_score(y_test_cls, model_cls.predict(X_test_cls)):.4f}")
    joblib.dump(model_cls, 'crop_classifier.joblib')

    # --- Part B: Yield Regressor ---
    X_reg = df.drop(['estimated_yield_kg_per_ha'], axis=1)
    y_reg = df['estimated_yield_kg_per_ha']
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
    
    # Using a fast XGBoost model
    model_reg = xgb.XGBRegressor(objective='reg:squarederror', random_state=42, n_estimators=150)
    model_reg.fit(X_train_reg, y_train_reg)
    joblib.dump(model_reg, 'yield_regressor.joblib')
    
    print("✅ Training complete. Models saved successfully.")

if __name__ == '__main__':
    run_training()