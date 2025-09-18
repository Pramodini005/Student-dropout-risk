import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import xgboost as xgb
import shap
import joblib
import warnings
import os

warnings.filterwarnings('ignore')

class StudentDropoutPredictor:
    """
    A comprehensive machine learning pipeline for predicting student dropout risk.
    """
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_names = None
        self.best_model = None
        self.best_model_name = None
        self.shap_explainer = None
        
    def load_and_explore_data(self, filepath='data/student_data.csv'):
        """Load and perform initial exploration of the dataset."""
        print("=" * 60)
        print("LOADING AND EXPLORING DATASET")
        print("=" * 60)
        
        # Load data
        self.df = pd.read_csv(filepath)
        print(f"Dataset shape: {self.df.shape}")
        print(f"Missing values: {self.df.isnull().sum().sum()}")
        
        # Basic statistics
        print("\nDataset Info:")
        print(self.df.info())
        
        print("\nFirst 5 rows:")
        print(self.df.head())
        
        print("\nTarget distribution:")
        target_counts = self.df['At_Risk'].value_counts()
        print(f"Not At Risk (0): {target_counts[0]} ({target_counts[0]/len(self.df)*100:.1f}%)")
        print(f"At Risk (1): {target_counts[1]} ({target_counts[1]/len(self.df)*100:.1f}%)")
        
        return self.df
    
    def preprocess_data(self):
        """Handle missing values and prepare features."""
        print("\n" + "=" * 60)
        print("DATA PREPROCESSING")
        print("=" * 60)
        
        # Handle missing values
        print("Handling missing values...")
        missing_before = self.df.isnull().sum().sum()
        
        # Fill missing values with median for numerical columns
        numerical_cols = ['Quiz_Average_Score', 'LMS_Logins']
        for col in numerical_cols:
            if col in self.df.columns and self.df[col].isnull().any():
                median_val = self.df[col].median()
                self.df[col].fillna(median_val, inplace=True)
                print(f"Filled {col} missing values with median: {median_val}")
        
        missing_after = self.df.isnull().sum().sum()
        print(f"Missing values before: {missing_before}, after: {missing_after}")
        
        # Prepare features and target
        feature_cols = ['Attendance_Percentage', 'Quiz_Average_Score', 'Assignment_Submissions', 
                       'LMS_Logins', 'Previous_Semester_GPA']
        
        self.X = self.df[feature_cols]
        self.y = self.df['At_Risk']
        self.feature_names = feature_cols
        
        print(f"Features shape: {self.X.shape}")
        print(f"Target shape: {self.y.shape}")
        
        # Feature scaling
        print("Applying feature scaling...")
        self.X_scaled = pd.DataFrame(
            self.scaler.fit_transform(self.X),
            columns=self.feature_names,
            index=self.X.index
        )
        
        return self.X, self.y, self.X_scaled
    
    def exploratory_data_analysis(self):
        """Perform comprehensive EDA with visualizations."""
        print("\n" + "=" * 60)
        print("EXPLORATORY DATA ANALYSIS")
        print("=" * 60)
        
        # Create EDA plots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Student Dropout Risk - Exploratory Data Analysis', fontsize=16, fontweight='bold')
        
        # 1. Target distribution
        axes[0, 0].pie(self.df['At_Risk'].value_counts(), labels=['Not At Risk', 'At Risk'], 
                      autopct='%1.1f%%', colors=['lightgreen', 'lightcoral'])
        axes[0, 0].set_title('Target Distribution')
        
        # 2. Attendance vs Risk
        sns.boxplot(data=self.df, x='At_Risk', y='Attendance_Percentage', ax=axes[0, 1])
        axes[0, 1].set_title('Attendance vs Risk')
        axes[0, 1].set_xticklabels(['Not At Risk', 'At Risk'])
        
        # 3. Quiz Score Distribution
        sns.histplot(data=self.df, x='Quiz_Average_Score', hue='At_Risk', 
                    bins=20, alpha=0.7, ax=axes[0, 2])
        axes[0, 2].set_title('Quiz Score Distribution by Risk')
        
        # 4. Assignment Submissions vs Risk
        sns.boxplot(data=self.df, x='At_Risk', y='Assignment_Submissions', ax=axes[1, 0])
        axes[1, 0].set_title('Assignment Submissions vs Risk')
        axes[1, 0].set_xticklabels(['Not At Risk', 'At Risk'])
        
        # 5. LMS Logins vs Risk
        sns.boxplot(data=self.df, x='At_Risk', y='LMS_Logins', ax=axes[1, 1])
        axes[1, 1].set_title('LMS Logins vs Risk')
        axes[1, 1].set_xticklabels(['Not At Risk', 'At Risk'])
        
        # 6. Previous GPA vs Risk
        sns.boxplot(data=self.df, x='At_Risk', y='Previous_Semester_GPA', ax=axes[1, 2])
        axes[1, 2].set_title('Previous GPA vs Risk')
        axes[1, 2].set_xticklabels(['Not At Risk', 'At Risk'])
        
        plt.tight_layout()
        plt.savefig('eda_plots.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Correlation matrix
        plt.figure(figsize=(10, 8))
        correlation_matrix = self.df[self.feature_names + ['At_Risk']].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, fmt='.2f')
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Feature statistics by risk group
        print("\nFeature Statistics by Risk Group:")
        risk_stats = self.df.groupby('At_Risk')[self.feature_names].agg(['mean', 'std'])
        print(risk_stats.round(2))
        
    def train_test_split_data(self, test_size=0.2, random_state=42):
        """Split data into training and testing sets."""
        print("\n" + "=" * 60)
        print("TRAIN/TEST SPLIT")
        print("=" * 60)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_scaled, self.y, test_size=test_size, random_state=random_state, 
            stratify=self.y
        )
        
        print(f"Training set: {self.X_train.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        print(f"Training set risk distribution: {self.y_train.value_counts().to_dict()}")
        print(f"Test set risk distribution: {self.y_test.value_counts().to_dict()}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_models(self):
        """Train multiple machine learning models."""
        print("\n" + "=" * 60)
        print("MODEL TRAINING")
        print("=" * 60)
        
        # Define models
        models_config = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss')
        }
        
        # Train each model
        for name, model in models_config.items():
            print(f"\nTraining {name}...")
            model.fit(self.X_train, self.y_train)
            self.models[name] = model
            
            # Cross-validation score
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5, scoring='accuracy')
            print(f"{name} - CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        print(f"\nTrained {len(self.models)} models successfully!")
        
    def evaluate_models(self):
        """Evaluate all trained models and identify the best performer."""
        print("\n" + "=" * 60)
        print("MODEL EVALUATION")
        print("=" * 60)
        
        results = []
        
        for name, model in self.models.items():
            # Predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            # Metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            roc_auc = roc_auc_score(self.y_test, y_pred_proba)
            
            results.append({
                'Model': name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'ROC-AUC': roc_auc
            })
            
            print(f"\n{name} Results:")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-Score: {f1:.4f}")
            print(f"ROC-AUC: {roc_auc:.4f}")
        
        # Create results DataFrame
        self.results_df = pd.DataFrame(results)
        print("\n" + "=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)
        print(self.results_df.round(4))
        
        # Identify best model (based on F1-score for balanced evaluation)
        best_idx = self.results_df['F1-Score'].idxmax()
        self.best_model_name = self.results_df.loc[best_idx, 'Model']
        self.best_model = self.models[self.best_model_name]
        
        print(f"\nBest Model: {self.best_model_name}")
        print(f"Best F1-Score: {self.results_df.loc[best_idx, 'F1-Score']:.4f}")
        
        # Detailed classification report for best model
        y_pred_best = self.best_model.predict(self.X_test)
        print(f"\nDetailed Classification Report for {self.best_model_name}:")
        print(classification_report(self.y_test, y_pred_best, 
                                  target_names=['Not At Risk', 'At Risk']))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred_best)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Not At Risk', 'At Risk'],
                   yticklabels=['Not At Risk', 'At Risk'])
        plt.title(f'Confusion Matrix - {self.best_model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return self.results_df
    
    def explain_with_shap(self):
        """Generate SHAP explanations for model interpretability."""
        print("\n" + "=" * 60)
        print("SHAP MODEL EXPLANATION")
        print("=" * 60)
        
        # Create SHAP explainer
        if self.best_model_name in ['Random Forest', 'XGBoost']:
            self.shap_explainer = shap.TreeExplainer(self.best_model)
        else:
            self.shap_explainer = shap.Explainer(self.best_model, self.X_train)
        
        # Calculate SHAP values
        print("Calculating SHAP values...")
        self.shap_values = self.shap_explainer.shap_values(self.X_test)
        
        # For binary classification, get the positive class SHAP values
        if len(self.shap_values) == 2:
            self.shap_values = self.shap_values[1]
        
        # Global feature importance
        plt.figure(figsize=(10, 6))
        shap.summary_plot(self.shap_values, self.X_test, feature_names=self.feature_names, 
                         show=False)
        plt.title('SHAP Feature Importance Summary')
        plt.tight_layout()
        plt.savefig('shap_summary.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Feature importance bar plot
        plt.figure(figsize=(10, 6))
        shap.summary_plot(self.shap_values, self.X_test, feature_names=self.feature_names, 
                         plot_type="bar", show=False)
        plt.title('SHAP Feature Importance (Bar Plot)')
        plt.tight_layout()
        plt.savefig('shap_bar.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Individual prediction explanation (first 3 at-risk students)
        at_risk_indices = self.y_test[self.y_test == 1].index[:3]
        
        print(f"\nSHAP Explanations for Individual At-Risk Students:")
        for i, idx in enumerate(at_risk_indices):
            test_idx = list(self.X_test.index).index(idx)
            print(f"\nStudent {idx} (At-Risk):")
            
            # Get feature values
            student_features = self.X_test.iloc[test_idx]
            print("Feature Values:")
            for feature, value in student_features.items():
                print(f"  {feature}: {value:.2f}")
            
            # SHAP values for this student
            student_shap = self.shap_values[test_idx]
            print("SHAP Contributions:")
            for feature, shap_val in zip(self.feature_names, student_shap):
                print(f"  {feature}: {shap_val:.4f}")
        
        print("\nSHAP analysis completed!")
        
    def save_model(self, filepath='models/trained_model.joblib'):
        """Save the best trained model and preprocessing components."""
        print("\n" + "=" * 60)
        print("SAVING MODEL")
        print("=" * 60)
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
        
        # Save model and preprocessing components
        model_package = {
            'model': self.best_model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_name': self.best_model_name,
            'results': self.results_df
        }
        
        joblib.dump(model_package, filepath)
        print(f"Model saved to: {filepath}")
        print(f"Best model: {self.best_model_name}")
        
        return filepath

def main():
    """Main execution function."""
    print("Student Dropout Prediction - ML Pipeline")
    print("=" * 60)
    
    # Initialize predictor
    predictor = StudentDropoutPredictor()
    
    # Execute pipeline
    try:
        # 1. Load and explore data
        predictor.load_and_explore_data()
        
        # 2. Preprocess data
        predictor.preprocess_data()
        
        # 3. Exploratory Data Analysis
        predictor.exploratory_data_analysis()
        
        # 4. Train/Test split
        predictor.train_test_split_data()
        
        # 5. Train models
        predictor.train_models()
        
        # 6. Evaluate models
        predictor.evaluate_models()
        
        # 7. SHAP explanations
        predictor.explain_with_shap()
        
        # 8. Save best model
        predictor.save_model()
        
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Best Model: {predictor.best_model_name}")
        print("Files generated:")
        print("- models/trained_model.joblib")
        print("- eda_plots.png")
        print("- correlation_matrix.png")
        print("- confusion_matrix.png")
        print("- shap_summary.png")
        print("- shap_bar.png")
        
    except Exception as e:
        print(f"Error in pipeline: {str(e)}")
        raise

if __name__ == "__main__":
    main()
