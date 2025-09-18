"""
Simple script to train the student dropout prediction model.
Run this first to generate the trained model for the Streamlit dashboard.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
import joblib
import os
import warnings

warnings.filterwarnings('ignore')

def train_and_save_model():
    """Train models and save the best one for the dashboard."""
    
    print("🎓 Training Student Dropout Prediction Model...")
    print("=" * 50)
    
    # Load data
    print("📊 Loading dataset...")
    df = pd.read_csv('data/student_data.csv')
    print(f"Dataset loaded: {df.shape[0]} students, {df.shape[1]} features")
    
    # Prepare features and target
    feature_names = ['Attendance_Percentage', 'Quiz_Average_Score', 'Assignment_Submissions', 
                    'LMS_Logins', 'Previous_Semester_GPA']
    
    X = df[feature_names]
    y = df['At_Risk']
    
    # Handle missing values
    X = X.fillna(X.median())
    
    # Split data
    print("🔄 Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    print("⚖️ Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    print("🤖 Training models...")
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss')
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        print(f"  Training {name}...")
        
        # Train model
        model.fit(X_train_scaled, y_train)
        trained_models[name] = model
        
        # Evaluate
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        results.append({
            'Model': name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'ROC-AUC': roc_auc
        })
        
        print(f"    F1-Score: {f1:.4f}")
    
    # Find best model
    results_df = pd.DataFrame(results)
    best_idx = results_df['F1-Score'].idxmax()
    best_model_name = results_df.loc[best_idx, 'Model']
    best_model = trained_models[best_model_name]
    
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   F1-Score: {results_df.loc[best_idx, 'F1-Score']:.4f}")
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Save model package
    print("💾 Saving model...")
    model_package = {
        'model': best_model,
        'scaler': scaler,
        'feature_names': feature_names,
        'model_name': best_model_name,
        'results': results_df
    }
    
    joblib.dump(model_package, 'models/trained_model.joblib')
    
    print("✅ Model training completed!")
    print(f"   Saved to: models/trained_model.joblib")
    print(f"   Best model: {best_model_name}")
    print("\n🚀 You can now run the Streamlit dashboard!")
    print("   Command: streamlit run dashboard/streamlit_app.py")

if __name__ == "__main__":
    train_and_save_model()
