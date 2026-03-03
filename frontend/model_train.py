import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib
import os

# Load data
base_dir = os.path.dirname(os.path.abspath(__file__))
# Check if running from frontend or root
if os.path.basename(base_dir) == 'frontend':
    csv_path = os.path.join(base_dir, '..', 'cardio_train.csv')
else:
    # Fallback if script is moved
    csv_path = os.path.join(base_dir, 'cardio_train.csv')

print(f"Looking for dataset at: {os.path.abspath(csv_path)}")

if not os.path.exists(csv_path):
    print(f"Error: Dataset not found at {csv_path}")
    exit(1)

try:
    df = pd.read_csv(csv_path, sep=';')
    print("Dataset loaded successfully.")
    
    # Drop id immediately
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
        print("Dropped 'id' column.")

    # IMPORTANT: Convert age from days to years to match app.py input
    df['age'] = (df['age'] / 365.25).round().astype(int)
    print("Converted age from days to years.")

    # Features and Target
    X = df.drop('cardio', axis=1)
    y = df['cardio']

    print(f"Features used: {list(X.columns)}")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train
    print("Training Random Forest Model...")
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42) # Added depth limit for better generalization
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc:.4f}")

    # Save - Force paths to be in the same directory as app.py
    model_path = os.path.join(base_dir, 'cardio_model.pkl')
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    
    scaler_path = os.path.join(base_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")

except Exception as e:
    print(f"An error occurred: {e}")
