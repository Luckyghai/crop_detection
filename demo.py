import os
import re
import joblib
import pandas as pd
import numpy as np
import requests

API_KEY = "732dcabcf35945408e764208250110"

VILLAGE_COORDS = {
    "anji": "20.85,78.54", "arvi": "21.00,78.23", "ashti": "21.21,78.20",
    "barbadi": "20.72,78.64", "bondapur": "20.67,78.73", "deoli": "20.65,78.48",
    "dhotra": "20.72,78.52", "dorli": "21.26,78.78", "ekurli": "20.59,78.69",
    "hinganghat": "20.55,78.84", "karanja": "21.16,78.41", "masala": "20.75,78.63",
    "pavnar": "20.78,78.67", "pulgaon": "20.72,78.32", "samudrapur": "20.64,78.96",
    "sawangi": "20.72,78.58", "seloo": "20.84,78.71", "sindi": "20.81,78.89",
    "waifad": "20.76,78.44", "wardha": "20.75,78.60"
}


try:
    crop_model = joblib.load('crop_classifier.joblib')
    yield_model = joblib.load('yield_regressor.joblib')
    scaler = joblib.load('scaler.pkl')
    encoders = joblib.load('encoders.pkl')
except FileNotFoundError as e:
    print(f"ERROR: A required file was not found. Please ensure all .joblib and .pkl files are present. Details: {e}")
    exit()
    
def get_live_weather(coords: str):
    if not API_KEY:
        print("ERROR: Weather API key is missing from the script.")
        return None
    
    url = f"http://api.weatherapi.com/v1/current.json?key={API_KEY}&q={coords}&aqi=yes"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        return {
            "weather": {
                "temperature": data['current']['temp_c'], "humidity": data['current']['humidity'],
                "wind_speedkmh": data['current']['wind_kph'], "cloud_cover": data['current']['cloud'],
                "rainfall": data['current']['precip_mm'], "last_updated": data['current']['last_updated']
            },
            "air_quality": data.get('air_quality', {})
        }
    except requests.exceptions.RequestException as e:
        print(f"ERROR: Could not fetch weather data. Details: {e}")
        return None

# --- MAIN DEMO FUNCTION ---
def run_demo():
    print("🌾 Welcome to the Crop Prediction Demo 🌾")
    print("-" * 40)
    
    village_name = input("Enter Village Name (e.g., Wardha): ").lower()
    if village_name not in VILLAGE_COORDS:
        print(f"Error: Village '{village_name}' not found.")
        return

    try:
        user_data = {
            "nitrogen": float(input("Enter Nitrogen (N) content: ")), "phosphorus": float(input("Enter Phosphorus (P) content: ")),
            "potassium": float(input("Enter Potassium (K) content: ")), "ph": float(input("Enter soil pH value: ")),
            "zinc": float(input("Enter Zinc (Zn) content: ")), "iron": float(input("Enter Iron (Fe) content: ")),
            "copper": float(input("Enter Copper (Cu) content: ")), "manganese": float(input("Enter Manganese (Mn) content: "))
        }
    except ValueError:
        print("Invalid input. Please enter numbers only.")
        return

    print("\nFetching live weather data...")
    coords = VILLAGE_COORDS[village_name]
    live_data = get_live_weather(coords)
    if not live_data: return

    input_data = user_data.copy()
    input_data.update(live_data['weather'])
    df = pd.DataFrame([input_data])
    
    df['npk_ratio'] = (df['nitrogen'] + df['phosphorus'] + df['potassium']) / 3
    df['village'] = encoders['village'].transform([village_name])[0]
    
    scaler_features = scaler.get_feature_names_out()
    df_for_scaling = df[scaler_features]
    scaled_values = scaler.transform(df_for_scaling)
    df[scaler_features] = scaled_values
    
    crop_features = crop_model.feature_names_in_
    crop_prediction_encoded = crop_model.predict(df[crop_features])
    predicted_crop_name = encoders['crop'].inverse_transform(crop_prediction_encoded)[0]
    
    df['crop'] = crop_prediction_encoded[0]
    yield_features = yield_model.feature_names_in_
    final_yield = yield_model.predict(df[yield_features])
    
    weather_details = live_data['weather']
    air_quality_details = live_data['air_quality']
    
    print("\n" + "=" * 50)
    print("              --- PREDICTION RESULTS ---")
    print("=" * 50)
    print(f"📍 Village: {village_name.title()}")
    print(f"🗓️  Report Time:\t{weather_details['last_updated']}")
    print("-" * 50)
    print("🌦️  Live Weather Details:")
    print(f"    - Temperature:\t{weather_details['temperature']} °C")
    print(f"    - Precipitation:\t{weather_details['rainfall']} mm")
    print(f"    - Humidity:\t\t{weather_details['humidity']} %")
    print(f"    - Cloud Cover:\t{weather_details['cloud_cover']} %")
    print(f"    - Wind Speed:\t{weather_details['wind_speedkmh']} km/h")
    if air_quality_details:
        print("🌬️  Air Quality (µg/m³):")
        print(f"    - CO: {air_quality_details.get('co', 0):.2f}\t| O₃: {air_quality_details.get('o3', 0):.2f}")
        print(f"    - NO₂: {air_quality_details.get('no2', 0):.2f}\t| SO₂: {air_quality_details.get('so2', 0):.2f}")
    print("-" * 50)
    print(f"✅ Recommended Crop:\t{predicted_crop_name}")
    print(f"⚖️  Estimated Yield:\t{round(final_yield[0], 2)} kg/ha")
    print("=" * 50)

if __name__ == "__main__":
    run_demo()