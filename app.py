import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for
from utils.model_utils import load_pipeline

app = Flask(__name__)


def execute_prediction(disease_name, form_data):
    """
    Loads runtime inference bundle, parses form input data strictly ordered
    matching training features layout, converts it into a DataFrame to satisfy
    scikit-learn's feature name requirements, scales elements, and executes prediction.
    It also appends the correct training confusion matrix plot filename to the response.
    """
    try:
        pipeline = load_pipeline(disease_name)
        model = pipeline['model']
        scaler = pipeline['scaler']
        feature_names = pipeline['feature_names']

        # Order inputs exactly according to saved feature arrays configuration
        ordered_inputs = []
        for feat in feature_names:
            val = form_data.get(feat)
            if val is None:
                raise ValueError(f"Missing variable attribute from form: {feat}")
            ordered_inputs.append(float(val))

        # Convert the single sample into a DataFrame with matching column headers
        sample_df = pd.DataFrame([ordered_inputs], columns=feature_names)

        # Scale and predict
        scaled_array = scaler.transform(sample_df)
        prediction = int(model.predict(scaled_array)[0])

        # DYNAMIC PLOT SELECTION:
        # Check which model architecture is packed inside your .pkl file
        # to match the exact filename string format created by evaluate.py
        model_type_name = type(model).__name__.lower()  # 'logisticregression' or 'randomforestclassifier'

        if 'logistic' in model_type_name:
            plot_file = f"{disease_name}_logistic_regression_cm.png"
        else:
            plot_file = f"{disease_name}_random_forest_cm.png"

        return {
            'success': True,
            'prediction': prediction,
            'disease': disease_name.capitalize(),
            'plot_image': plot_file
        }
    except Exception as e:
        import traceback
        print(f"\n[DEBUG EXCEPTION TRACE] Failure in {disease_name} pipeline:")
        print(traceback.format_exc())  # Explicitly logs the exact breakdown to your console

        return {
            'success': False,
            'error': f"Inference pipeline execution failure: {str(e) if str(e) else type(e).__name__}"
        }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/diabetes')
def diabetes():
    return render_template('diabetes.html')


@app.route('/heart')
def heart():
    return render_template('heart.html')


@app.route('/liver')
def liver():
    return render_template('liver.html')


@app.route('/kidney')
def kidney():
    return render_template('kidney.html')


@app.route('/predict_diabetes', methods=['POST'])
def predict_diabetes():
    res = execute_prediction('diabetes', request.form)
    return render_template('result.html', result=res)


@app.route('/predict_heart', methods=['POST'])
def predict_heart():
    res = execute_prediction('heart', request.form)
    return render_template('result.html', result=res)


@app.route('/predict_liver', methods=['POST'])
def predict_liver():
    res = execute_prediction('liver', request.form)
    return render_template('result.html', result=res)


@app.route('/predict_kidney', methods=['POST'])
def predict_kidney():
    res = execute_prediction('kidney', request.form)
    return render_template('result.html', result=res)


if __name__ == '__main__':
    if not os.path.exists('models/diabetes.pkl'):
        print("\n" + "#" * 70 + "\n[WARNING]: Model files not detected in 'models/' directory.\n"
                                "Please execute the script: 'python training/train_diabetes.py' (and others) before running app.\n" + "#" * 70 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=True)