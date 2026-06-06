import os
import joblib

# Dynamically locate the absolute path of the project's root folder (MedPredict/)
# This looks up two levels from this file (utils/ -> project_root/)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

def save_pipeline(model, scaler, feature_names, disease_name):
    """
    Saves the trained model package strictly into the root /models folder.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    payload = {
        'model': model,
        'scaler': scaler,
        'feature_names': feature_names
    }
    path = os.path.join(MODELS_DIR, f'{disease_name}.pkl')
    joblib.dump(payload, path)
    print(f"[SUCCESS] Saved clean {disease_name} package to absolute path: {path}")

def load_pipeline(disease_name):
    """
    Loads the dictionary pipeline payload from the root /models folder.
    """
    path = os.path.join(MODELS_DIR, f'{disease_name}.pkl')
    if not os.path.exists(path):
        raise FileNotFoundError(f"No trained pipeline bundle found at {path}. Please run training phase first.")
    return joblib.load(path)