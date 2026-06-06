import os
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')  # Headless backend to prevent rendering windows
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Import our custom preprocessing engines
from utils.preprocess import (
    preprocess_diabetes,
    preprocess_liver,
    preprocess_heart,
    preprocess_kidney
)
from utils.model_utils import save_pipeline

# Setup absolute directory pathways relative to this root script
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, 'static', 'plots')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')  # Saved to a root level reports folder now!


def evaluate_and_report_internal(y_true, y_pred, model_name, disease_name):
    """
    Standalone evaluation module. Saves analytics text metrics to root /reports/
    and saves matrix visualizations directly to root /static/plots/.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    acc = accuracy_score(y_true, y_pred)
    cr = classification_report(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    # Save performance metrics text report
    report_path = os.path.join(REPORTS_DIR, f'{disease_name}_{model_name.lower().replace(" ", "_")}_report.txt')
    with open(report_path, 'w') as f:
        f.write(f"Disease Evaluation: {disease_name.upper()}\n")
        f.write(f"Model Architecture Engine: {model_name}\n")
        f.write(f"Accuracy Score: {acc:.4f}\n\n")
        f.write("Classification Metrics Matrix Details:\n")
        f.write(cr)

    # Generate and save Seaborn Matrix plots
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'{disease_name.capitalize()} - {model_name} Confusion Matrix')
    plt.ylabel('Actual Category Label')
    plt.xlabel('Predicted Category Label')
    plt.tight_layout()

    plot_path = os.path.join(PLOTS_DIR, f'{disease_name}_{model_name.lower().replace(" ", "_")}_cm.png')
    plt.savefig(plot_path)
    plt.close()

    print(f"[METRICS SUCCESS] Saved validation chart to absolute path: {plot_path}")
    return acc


# Configuration registry mapping each disease to its data file, cleaning engine, and model
DATASET_REGISTRY = {
    'diabetes': {
        'file': 'datasets/diabetes.csv',
        'cleaner': preprocess_diabetes,
        'model': RandomForestClassifier(n_estimators=100, random_state=42)
    },
    'liver': {
        'file': 'datasets/Indian Liver Patient Dataset (ILPD).csv',
        'cleaner': preprocess_liver,
        'model': LogisticRegression(max_iter=1000, random_state=42)
    },
    'heart': {
        'file': 'datasets/HeartDiseaseTrain-Test.csv',
        'cleaner': preprocess_heart,
        'model': RandomForestClassifier(n_estimators=100, random_state=42)
    },
    'kidney': {
        'file': 'datasets/kidney_disease.csv',
        'cleaner': preprocess_kidney,
        'model': RandomForestClassifier(n_estimators=100, random_state=42)
    }
}


def run_production_pipeline():
    print("🚀 Starting Medical Analytics Training Pipeline on Real Datasets...\n" + "=" * 70)

    for disease, config in DATASET_REGISTRY.items():
        print(f"\n📦 Processing Pipeline: [{disease.upper()}]")

        # Resolve target data path
        target_file_path = os.path.join(BASE_DIR, config['file'])
        if not os.path.exists(target_file_path):
            print(f"❌ Error: Missing file {target_file_path}. Skipping.")
            continue

        df = pd.read_csv(target_file_path)

        # Run custom preprocessor structure
        X, y = config['cleaner'](df)
        feature_names = list(X.columns)

        # Train-Test Split with stratification
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # Standard Feature Scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Fit Machine Learning Model
        model = config['model']
        model.fit(X_train_scaled, y_train)

        # Evaluate model using our integrated internal evaluator
        y_pred = model.predict(X_test_scaled)
        model_name = "Random Forest" if isinstance(model, RandomForestClassifier) else "Logistic Regression"
        accuracy = evaluate_and_report_internal(y_test, y_pred, model_name, disease)

        # Save structural inference package directly into root /models/
        save_pipeline(model, scaler, feature_names, disease)
        print(f"✅ [{disease.upper()}] Pipeline Complete. Accuracy: {accuracy * 100:.2f}%")

    print("\n" + "=" * 70 + "\n🎉 All real datasets trained and validated successfully!")


if __name__ == '__main__':
    run_production_pipeline()