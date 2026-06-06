import pandas as pd
import numpy as np


def preprocess_diabetes(df):
    """Clean Diabetes dataset - standard numeric structure."""
    df_clean = df.copy()
    X = df_clean.drop(columns=['Outcome'])
    y = df_clean['Outcome']
    return X, y


def preprocess_liver(df):
    """Clean Liver dataset - maps gender text and forces target labels to 0 and 1."""
    df_clean = df.copy()

    # Map text gender to binary values
    gender_map = {'Male': 1, 'Female': 0}
    df_clean['gender'] = df_clean['gender'].map(gender_map).fillna(1)

    # Convert Target: Real dataset uses 1 (Patient) and 2 (Healthy)
    # We must remap 2 to 0 to make it standard binary classification
    df_clean['is_patient'] = df_clean['is_patient'].map({1: 1, 2: 0})

    # Clean up empty data cells using median values
    if df_clean.isnull().sum().sum() > 0:
        df_clean = df_clean.fillna(df_clean.median())

    X = df_clean.drop(columns=['is_patient'])
    y = df_clean['is_patient']
    return X, y


def preprocess_heart(df):
    """Clean Heart dataset - converts categorical text records to integers."""
    df_clean = df.copy()

    # Explicit mapping directories for all categorical string columns
    mappings = {
        'sex': {'Male': 1, 'Female': 0},
        'chest_pain_type': {'Typical angina': 0, 'Atypical angina': 1, 'Non-anginal pain': 2, 'Asymptomatic': 3},
        'fasting_blood_sugar': {'Lower than 120mg/ml': 0, 'Greater than 120mg/ml': 1},
        'rest_ecg': {'Normal': 0, 'ST-T wave abnormality': 1, 'Left ventricular hypertrophy': 2},
        'exercise_induced_angina': {'No': 0, 'Yes': 1},
        'slope': {'Upsloping': 0, 'Flat': 1, 'Downsloping': 2},
        'vessels_colored_by_flourosopy': {'Zero': 0, 'One': 1, 'Two': 2, 'Three': 3, 'Four': 4},
        'thalassemia': {'No': 0, 'Normal': 1, 'Fixed defect': 2, 'Reversible defect': 3}
    }

    for col, mapping in mappings.items():
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].map(mapping).fillna(0).astype(int)

    X = df_clean.drop(columns=['target'])
    y = df_clean['target']
    return X, y


def preprocess_kidney(df):
    """Clean Kidney dataset - strips labels, drops IDs, handles empty cells and encodes strings."""
    df_clean = df.copy()

    # Strip accidental trailing spaces from column names if present
    df_clean.columns = df_clean.columns.str.strip()

    # Discard index tracker ID values if present
    if 'id' in df_clean.columns:
        df_clean = df_clean.drop(columns=['id'])

    # Map target strings to binary values
    # Strip whitespace from values to handle things like 'ckd ' safely
    if df_clean['classification'].dtype == 'O':
        df_clean['classification'] = df_clean['classification'].astype(str).str.strip()
        df_clean['classification'] = df_clean['classification'].map({'ckd': 1, 'notckd': 0}).fillna(0)

    # Standard text encoders for structural kidney variables
    binary_text_cols = {
        'rbc': {'normal': 1, 'abnormal': 0},
        'pc': {'normal': 1, 'abnormal': 0},
        'pcc': {'present': 1, 'notpresent': 0},
        'ba': {'present': 1, 'notpresent': 0},
        'htn': {'yes': 1, 'no': 0},
        'dm': {'yes': 1, 'no': 0},
        'cad': {'yes': 1, 'no': 0},
        'appet': {'good': 1, 'poor': 0},
        'pe': {'yes': 1, 'no': 0},
        'ane': {'yes': 1, 'no': 0}
    }

    for col, mapping in binary_text_cols.items():
        if col in df_clean.columns:
            # Clean string spaces before mapping
            if df_clean[col].dtype == 'O':
                df_clean[col] = df_clean[col].astype(str).str.strip()
            df_clean[col] = df_clean[col].map(mapping)

    # Convert object columns containing hidden numbers to floating metrics safely
    for col in df_clean.columns:
        if df_clean[col].dtype == 'O':
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

    # Impute remaining missing values/empty blocks using the column median values
    df_clean = df_clean.apply(lambda x: x.fillna(x.median()) if x.isnull().any() else x)

    X = df_clean.drop(columns=['classification'])
    y = df_clean['classification'].astype(int)
    return X, y