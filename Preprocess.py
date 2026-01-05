import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
import re

def run_preprocessing():
    print("--- [1/3] Starting Data Preprocessing... ---")
    try:
        df = pd.read_csv('Updated_Realistic_Wardha_Agri_Dataset-_1_.csv')
    except FileNotFoundError:
        print("FATAL ERROR: The original dataset was not found.")
        return

    # Convert village names to lowercase first for consistency
    df['Village'] = df['Village'].str.lower()
    
    # Clean all column names to a standard format
    df.columns = [re.sub(r'[^A-Za-z0-9_]+', '', col).lower() for col in df.columns]
    
    # Feature Engineering
    df['npk_ratio'] = (df['nitrogen'] + df['phosphorus'] + df['potassium']) / 3
    
    # Encode categorical features
    categorical_features = ['village', 'crop']
    encoders = {}
    for col in categorical_features:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    with open('encoders.pkl', 'wb') as f: pickle.dump(encoders, f)

    # CRITICAL FIX: Define numerical features *without* the target variable
    numerical_features = [col for col in df.columns if df[col].dtype in ['int64', 'float64'] and col not in ['village', 'crop', 'estimated_yield_kg_per_ha']]

    # Fit and save the scaler ONLY on the input features
    scaler = StandardScaler()
    df[numerical_features] = scaler.fit_transform(df[numerical_features])
    with open('scaler.pkl', 'wb') as f: pickle.dump(scaler, f)

    df.to_csv('preprocessed_crop_data.csv', index=False)
    print("✅ Preprocessing complete. All files are now correct.")

if __name__ == '__main__':
    run_preprocessing()