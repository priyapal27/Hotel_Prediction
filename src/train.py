import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import joblib
import os
from src.evaluate import evaluate_model

def train_models(df, target_col='booking_status'):
    """
    Trains multiple models and selects the best one.
    
    Args:
        df (pd.DataFrame): Preprocessed DataFrame.
        target_col (str): Name of the target column.
        
    Returns:
        best_model: The best trained model.
    """
    print("--- Starting Model Training ---")
    
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Handle Class Imbalance
    print("Applying SMOTE to handle class imbalance...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    print(f"Original train shape: {X_train.shape}, Resampled train shape: {X_train_resampled.shape}")
    
    # Initialize Models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_resampled, y_train_resampled)
        metrics = evaluate_model(model, X_test, y_test, name)
        results.append(metrics)
        trained_models[name] = model
        
    # Hyperparameter Tuning for Random Forest (as an example)
    print("\n--- Hyperparameter Tuning (Random Forest) ---")
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5]
    }
    
    grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, scoring='f1', n_jobs=-1)
    grid_search.fit(X_train_resampled, y_train_resampled)
    
    best_rf = grid_search.best_estimator_
    print(f"Best Parameters: {grid_search.best_params_}")
    
    # Evaluate Best Model
    best_metrics = evaluate_model(best_rf, X_test, y_test, "Tuned Random Forest")
    results.append(best_metrics)
    trained_models["Tuned Random Forest"] = best_rf
    
    # Compare Models
    results_df = pd.DataFrame(results)
    print("\n--- Model Comparison ---")
    print(results_df)
    
    # Select Best Model based on F1 Score
    best_model_name = results_df.loc[results_df['F1 Score'].idxmax()]['Model']
    best_model = trained_models[best_model_name]
    print(f"\nBest Model: {best_model_name}")
    
    # Feature Importance (if applicable)
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        feature_names = X.columns
        feature_imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        feature_imp_df = feature_imp_df.sort_values(by='Importance', ascending=False).head(10)
        
        print("\nTop 10 Important Features:")
        print(feature_imp_df)
        
    # Save Best Model
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_model.pkl")
    print("Saved best model to models/best_model.pkl")
    
    return best_model
