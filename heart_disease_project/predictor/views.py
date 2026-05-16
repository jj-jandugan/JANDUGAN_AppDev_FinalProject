import os
import joblib
import pandas as pd
from django.shortcuts import render
from django.conf import settings

# 1. Define the paths to your saved files
MODEL_PATH = os.path.join(settings.BASE_DIR, 'predictor', 'ml_models', 'random_forest_model.pkl')
SCALER_PATH = os.path.join(settings.BASE_DIR, 'predictor', 'ml_models', 'standard_scaler.pkl')

# 2. Load the doctor (model) and translator (scaler) into memory
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

def predict_heart_disease(request):
    # If the user submits the form (POST request)
    if request.method == 'POST':
        try:
            # Grab the 13 raw inputs from the HTML form
            age = float(request.POST.get('age'))
            sex = float(request.POST.get('sex'))
            cp = float(request.POST.get('cp'))
            trestbps = float(request.POST.get('trestbps'))
            chol = float(request.POST.get('chol'))
            fbs = float(request.POST.get('fbs'))
            restecg = float(request.POST.get('restecg'))
            thalach = float(request.POST.get('thalach'))
            exang = float(request.POST.get('exang'))
            oldpeak = float(request.POST.get('oldpeak'))
            slope = float(request.POST.get('slope'))
            ca = float(request.POST.get('ca'))
            thal = float(request.POST.get('thal'))

            # --- NEW: RECREATE FEATURE ENGINEERING ---
            # 1. Calculate Percent Max HR
            percent_max_hr = thalach / (220 - age)

            # 2. Calculate Age Group (bins: [0, 45, 60, 100], labels: [0, 1, 2])
            if age <= 45:
                age_group = 0
            elif age <= 60:
                age_group = 1
            else:
                age_group = 2
            # -----------------------------------------

            # Put ALL 15 features into a Pandas DataFrame exactly how the model expects it
            input_data = pd.DataFrame([[
                age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, percent_max_hr, age_group
            ]], columns=[
                'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'percent_max_hr', 'age_group'
            ])

            # Scale ONLY the continuous numerical columns using the 'scaler' (Add percent_max_hr here!)
            numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'percent_max_hr']
            input_data[numerical_cols] = scaler.transform(input_data[numerical_cols])

            # Predict using the 'model'
            prediction = model.predict(input_data)[0]

            # Translate the 0 or 1 into a readable result
            if prediction == 1:
                result = "High Risk of Heart Disease"
            else:
                result = "Low Risk / No Heart Disease Detected"

            # Send the result to the results page
            return render(request, 'result.html', {'result': result})

        except Exception as e:
            # If something goes wrong, show an error
            return render(request, 'predict.html', {'error': f"Error processing data: {e}"})

    # If they just visit the page normally, show them the empty form
    return render(request, 'predict.html')