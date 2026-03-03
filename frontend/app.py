import pandas as pd
import json
import os
import joblib
import shap
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, jsonify, session
from smart_assistant import SmartAssistant
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'cardio_ai_secret_key_2026' # Required for session
assistant = SmartAssistant()

# Global variables
model = None
scaler = None
explainer = None
base_dir = os.path.dirname(os.path.abspath(__file__))

# Feature names must match training columns exactly
FEATURE_NAMES = ['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'smoke', 'alco', 'active']

def load_model():
    global model, explainer, scaler
    model_path = os.path.join(base_dir, 'cardio_model.pkl')
    scaler_path = os.path.join(base_dir, 'scaler.pkl')
    try:
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            
            # Check model type to choose correct explainer
            try:
                # For Tree-based models (Random Forest, Decision Tree)
                if hasattr(model, 'estimators_'): 
                    explainer = shap.TreeExplainer(model)
                # For Linear models (Logistic Regression)
                else:
                     # LinearExplainer works best with a background dataset, but we'll try without or use a small summary if available
                     # For simplicity in this context, we might skip SHAP or use a generic one if possible. 
                     # Ideally: explainer = shap.LinearExplainer(model, X_train_summary)
                     # But we don't have X_train here. 
                     # Using a dummy masker or KernelExplainer is computationally expensive.
                     # Let's try LinearExplainer with independent masking (assuming scaling puts it near 0)
                     # OR just handle the specific coefficients for LogReg interpretability if SHAP fails.
                     # Let's try LinearExplainer with a simple zero background for scaled data
                     masker = np.zeros((1, len(FEATURE_NAMES)))
                     explainer = shap.LinearExplainer(model, masker)

            except Exception as e:
                print(f"SHAP initialization warning: {e}")
                explainer = None

            print("Model, Scaler and Explainer loaded successfully.")
        else:
            print("Model file not found. Please run model_train.py first.")
    except Exception as e:
        print(f"Error loading model: {e}")

# Load dataset for dashboard (optional, but good for context)
try:
    csv_path = os.path.join(base_dir, '..', 'cardio_train.csv')
    df = pd.read_csv(csv_path, sep=';')
except Exception as e:
    print(f"Error loading data: {e}")
    print(f"Error loading data: {e}")
    # Initialize empty dataframe with expected columns to prevent errors if referenced elsewhere
    df = pd.DataFrame(columns=['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'cardio'])

# Load model on startup
load_model()

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/dashboard')
def dashboard():
    if df.empty:
        age_labels, age_data, chol_labels, chol_data, smoke_labels, smoke_data = [], [], [], [], [], []
        bmi_labels, bmi_data, gender_labels, gender_data = [], [], [], []
        bp_age_labels, bp_sys_data, bp_dia_data = [], [], []
        gluc_labels, gluc_data = [], []
        lifestyle_labels, risk_bad, risk_good = [], [], []
        kpis = {}
    else:
        # --- Existing Charts ---
        # 1. Cardiovascular Disease by Age (Years)
        df['age_years'] = (df['age'] / 365).astype(int)
        age_stats = df.groupby('age_years')['cardio'].sum().reset_index()
        age_stats = age_stats[(age_stats['age_years'] >= 30) & (age_stats['age_years'] <= 65)]
        age_labels = age_stats['age_years'].tolist()
        age_data = age_stats['cardio'].tolist()

        # 2. Disease % by Cholesterol
        chol_stats = df.groupby('cholesterol')['cardio'].mean() * 100
        chol_labels = ["Normal", "Above Normal", "Well Above Normal"]
        chol_data = [round(chol_stats.get(1, 0), 1), round(chol_stats.get(2, 0), 1), round(chol_stats.get(3, 0), 1)]

        # 3. Disease vs Smoking (Count)
        smoke_stats = df.groupby('smoke')['cardio'].sum()
        smoke_labels = ["Non-Smoker", "Smoker"]
        smoke_data = [int(smoke_stats.get(0, 0)), int(smoke_stats.get(1, 0))]

        # --- New Analytics ---
        
        # 4. BMI Analysis
        # Calculate BMI: weight (kg) / height (m)^2
        df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)
        
        def categorize_bmi(bmi):
            if bmi < 18.5: return 'Underweight'
            elif 18.5 <= bmi < 25: return 'Normal'
            elif 25 <= bmi < 30: return 'Overweight'
            else: return 'Obese'
            
        df['bmi_cat'] = df['bmi'].apply(categorize_bmi)
        # Calculate cardio % per category
        bmi_stats = df.groupby('bmi_cat')['cardio'].mean() * 100
        # Sort order: Underweight, Normal, Overweight, Obese
        bmi_order = ['Underweight', 'Normal', 'Overweight', 'Obese']
        bmi_labels = bmi_order
        bmi_data = [round(bmi_stats.get(cat, 0), 1) for cat in bmi_order]

        # 5. Gender Distribution of Cardio Cases
        # Gender 1: Female, 2: Male (usually in this dataset)
        gender_stats = df[df['cardio'] == 1]['gender'].value_counts()
        gender_labels = ['Women', 'Men']
        gender_data = [int(gender_stats.get(1, 0)), int(gender_stats.get(2, 0))]

        # 6. Blood Pressure Trends by Age
        # Group by age and take mean of ap_hi and ap_lo
        bp_stats = df.groupby('age_years')[['ap_hi', 'ap_lo']].mean().reset_index()
        # Filter unreasonable values for cleaner chart
        bp_stats = bp_stats[(bp_stats['ap_hi'] > 80) & (bp_stats['ap_hi'] < 200)] 
        bp_stats = bp_stats[(bp_stats['age_years'] >= 30) & (bp_stats['age_years'] <= 65)]
        
        bp_age_labels = bp_stats['age_years'].tolist()
        bp_sys_data = [round(x, 1) for x in bp_stats['ap_hi'].tolist()]
        bp_dia_data = [round(x, 1) for x in bp_stats['ap_lo'].tolist()]

        kpis = {
            'total_patients': f"{len(df):,}",
            'avg_age': round(df['age_years'].mean(), 1),
            'avg_bmi': round(df['bmi'].mean(), 1),
            'high_risk_pct': round(df['cardio'].mean() * 100, 1)
        }

        # 8. Glucose Level Analysis
        # 1: Normal, 2: Above Normal, 3: Well Above Normal
        gluc_stats = df.groupby('gluc')['cardio'].mean() * 100
        gluc_labels = ["Normal", "Above Normal", "Well Above Normal"]
        gluc_data = [round(gluc_stats.get(1, 0), 1), round(gluc_stats.get(2, 0), 1), round(gluc_stats.get(3, 0), 1)]

        # 9. Lifestyle Impact Analysis (Alcohol & Activity)
        # Alcohol
        alco_stats = df.groupby('alco')['cardio'].mean() * 100
        # Activity
        active_stats = df.groupby('active')['cardio'].mean() * 100
        
        # Combined Lifestyle Risk Chart Data
        # Comparison of "Bad Habit" vs "Good Habit" risk
        # We will show risk % for: Smoker, Drinker, Inactive vs Non-Smoker, Non-Drinker, Active
        lifestyle_labels = ['Smoking', 'Alcohol', 'Inactivity']
        
        # Risk if YOU DO the bad habit (Smoke=1, Alco=1, Active=0)
        risk_bad = [
            round(df[df['smoke']==1]['cardio'].mean()*100, 1),
            round(df[df['alco']==1]['cardio'].mean()*100, 1),
            round(df[df['active']==0]['cardio'].mean()*100, 1)
        ]
        
        # Risk if you DON'T (Smoke=0, Alco=0, Active=1)
        risk_good = [
            round(df[df['smoke']==0]['cardio'].mean()*100, 1),
            round(df[df['alco']==0]['cardio'].mean()*100, 1),
            round(df[df['active']==1]['cardio'].mean()*100, 1)
        ]

    insights = assistant.generate_insights()
    activities = assistant.activities[-5:]
    
    return render_template('dashboard.html', 
                         age_labels=json.dumps(age_labels), 
                         age_data=json.dumps(age_data),
                         chol_labels=json.dumps(chol_labels),
                         chol_data=json.dumps(chol_data),
                         smoke_labels=json.dumps(smoke_labels),
                         smoke_data=json.dumps(smoke_data),
                         bmi_labels=json.dumps(bmi_labels),
                         bmi_data=json.dumps(bmi_data),
                         gender_labels=json.dumps(gender_labels),
                         gender_data=json.dumps(gender_data),
                         bp_age_labels=json.dumps(bp_age_labels),
                         bp_sys_data=json.dumps(bp_sys_data),
                         bp_dia_data=json.dumps(bp_dia_data),
                         gluc_labels=json.dumps(gluc_labels),
                         gluc_data=json.dumps(gluc_data),
                         lifestyle_labels=json.dumps(lifestyle_labels),
                         risk_bad=json.dumps(risk_bad),
                         risk_good=json.dumps(risk_good),
                         kpis=kpis,
                         insights=insights,
                         activities=activities)

@app.route('/log_activity', methods=['POST'])
def log_activity():
    date = request.form.get('date')
    steps = request.form.get('steps')
    atype = request.form.get('type')
    duration = request.form.get('duration')
    hr = request.form.get('heart_rate')
    assistant.log_activity(date, steps, atype, duration, hr)
    return redirect(url_for('dashboard'))

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    prediction_text = None
    risk_score = None
    shap_data = None
    insight = None
    
    if request.method == 'POST':
        try:
            if not model:
                return render_template('assessment.html', prediction="Error: Model not loaded. Please train the model first.")

            # Extract features
            age_years = float(request.form.get('age'))
            gender = int(request.form.get('gender'))
            height = int(request.form.get('height'))
            weight = float(request.form.get('weight'))
            ap_hi = int(request.form.get('ap_hi'))
            ap_lo = int(request.form.get('ap_lo'))
            cholesterol = int(request.form.get('cholesterol'))
            gluc = int(request.form.get('gluc'))
            smoke = 1 if 'smoke' in request.form else 0
            alco = 1 if 'alco' in request.form else 0
            active = 1 if 'active' in request.form else 0

            # Create input array
            input_data = pd.DataFrame([[age_years, gender, height, weight, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active]], 
                                      columns=FEATURE_NAMES)
            
            # Scale input
            if scaler:
                input_scaled = scaler.transform(input_data)
            else:
                input_scaled = input_data # Fallback/Error case
            
            # Predict
            prob = model.predict_proba(input_scaled)[0][1] # Probability of class 1 (Cardio Disease)
            risk_score = round(prob * 100, 1)
            
            prediction_text = f"Diagnosis: {'High' if prob > 0.5 else 'Low'} Probability ({risk_score}%)"

            # SHAP Explanation
            if explainer:
                 # SHAP expects the *model input* (scaled data)
                 shap_values = explainer.shap_values(input_scaled)
                 
                 # shap_values structure depends on explainer type
                 if isinstance(shap_values, list): # TreeExplainer with classification usually returns list [class0, class1]
                     shap_vals = shap_values[1][0]
                 elif len(shap_values.shape) > 1 and shap_values.shape[1] > 1: # LinearExplainer might return (1, n_features) or (1,) depending
                     # For binary classification LogReg, LinearExplainer usually returns just coefficients*x difference from base
                     # It might be (1, Features)
                     shap_vals = shap_values[0]
                 else:
                     shap_vals = shap_values

                 # Package SHAP data for frontend
                 shap_output = []
                 for name, val in zip(FEATURE_NAMES, shap_vals):
                     shap_output.append({'feature': name, 'impact': round(float(val), 4), 'value': float(input_data[name].values[0])})
            else:
                 shap_output = []
            
            # Sort by absolute impact
            shap_output.sort(key=lambda x: abs(x['impact']), reverse=True)
            shap_data = shap_output[:5] # Top 5 contributors

            # Generate Insight
            row_series = input_data.iloc[0]
            insight = assistant.generate_insight(row_series) if assistant else "No insight available."



        except Exception as e:
            prediction_text = f"Error in processing: {e}"
            print(f"Prediction Error: {e}")
            insight = None

    return render_template('assessment.html', prediction=prediction_text, risk_score=risk_score, shap_data=shap_data, insight=insight)

@app.route('/simulate_impact', methods=['POST'])
def simulate_impact():
    """API endpoint to simulate future impact of lifestyle changes"""
    try:
        data = request.json
        # Parse inputs
        current_features = data.get('features')
        
        # Create DataFrame from current features
        input_df = pd.DataFrame([current_features], columns=FEATURE_NAMES)
        
        # Scale input
        if scaler:
            input_scaled = scaler.transform(input_df)
        else:
            input_scaled = input_df

        # Calculate current risk
        current_prob = model.predict_proba(input_scaled)[0][1]
        
        # Scenarios to test
        scenarios = []
        
        # Scenario 1: Reduce Weight by 5%
        improved_weight_df = input_df.copy()
        improved_weight_df['weight'] = improved_weight_df['weight'] * 0.95
        
        if scaler:
            weight_scaled = scaler.transform(improved_weight_df)
        else:
            weight_scaled = improved_weight_df
            
        weight_prob = model.predict_proba(weight_scaled)[0][1]
        scenarios.append({
            'name': 'Lose 5% Weight',
            'change': round((current_prob - weight_prob) * 100, 1),
            'new_risk': round(weight_prob * 100, 1)
        })

        # Scenario 2: Stop Smoking (if smoker)
        if input_df['smoke'].values[0] == 1:
            no_smoke_df = input_df.copy()
            no_smoke_df['smoke'] = 0
            
            if scaler:
                smoke_scaled = scaler.transform(no_smoke_df)
            else:
                smoke_scaled = no_smoke_df
                
            smoke_prob = model.predict_proba(smoke_scaled)[0][1]
            scenarios.append({
                'name': 'Quit Smoking',
                'change': round((current_prob - smoke_prob) * 100, 1),
                'new_risk': round(smoke_prob * 100, 1)
            })
            
        # Scenario 3: Normalize BP (if high)
        if input_df['ap_hi'].values[0] > 120:
            norm_bp_df = input_df.copy()
            norm_bp_df['ap_hi'] = 120
           
            if scaler:
                bp_scaled = scaler.transform(norm_bp_df)
            else:
                bp_scaled = norm_bp_df
                
            bp_prob = model.predict_proba(bp_scaled)[0][1]
            scenarios.append({
                'name': 'Normalize Blood Pressure',
                'change': round((current_prob - bp_prob) * 100, 1),
                'new_risk': round(bp_prob * 100, 1)
            })

        return jsonify({'current_risk': round(current_prob * 100, 1), 'scenarios': scenarios})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500



@app.route('/tips')
def tips():
    return render_template('tips.html')





@app.route('/privacy')
def privacy():
    return render_template('privacy_policy.html')

@app.route('/terms')
def terms():
    return render_template('terms_of_service.html')

if __name__ == '__main__':
    app.run(debug=True)
