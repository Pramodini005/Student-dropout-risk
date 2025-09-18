import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import shap
from sklearn.preprocessing import StandardScaler
import warnings
import os

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Student Dropout Risk Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .risk-high {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .risk-medium {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .risk-low {
        background-color: #e8f5e8;
        border-left: 4px solid #4caf50;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_model():
    """Load the trained model and preprocessing components."""
    try:
        model_path = '../models/trained_model.joblib'
        if not os.path.exists(model_path):
            model_path = 'models/trained_model.joblib'
        
        model_package = joblib.load(model_path)
        return model_package
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

@st.cache_data
def load_sample_data():
    """Load sample data for demonstration."""
    try:
        data_path = '../data/student_data.csv'
        if not os.path.exists(data_path):
            data_path = 'data/student_data.csv'
        
        return pd.read_csv(data_path)
    except Exception as e:
        st.error(f"Error loading sample data: {str(e)}")
        return None

def get_risk_level(probability):
    """Convert probability to risk level."""
    if probability >= 0.7:
        return "High", "🔴"
    elif probability >= 0.4:
        return "Medium", "🟡"
    else:
        return "Low", "🟢"

def create_gauge_chart(probability, title):
    """Create a gauge chart for risk probability."""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = probability * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title},
        delta = {'reference': 50},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 40], 'color': "lightgreen"},
                {'range': [40, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    
    fig.update_layout(height=300)
    return fig

def explain_prediction_shap(model, scaler, feature_names, student_data):
    """Generate SHAP explanation for a single prediction."""
    try:
        # Scale the input data
        student_scaled = scaler.transform([student_data])
        
        # Create SHAP explainer
        if hasattr(model, 'predict_proba'):
            explainer = shap.Explainer(model, np.zeros((1, len(feature_names))))
        else:
            explainer = shap.TreeExplainer(model)
        
        # Calculate SHAP values
        shap_values = explainer.shap_values(student_scaled)
        
        # For binary classification, get positive class
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_values = shap_values[1]
        
        return shap_values[0]
    except Exception as e:
        st.error(f"Error generating SHAP explanation: {str(e)}")
        return None

def main():
    """Main dashboard application."""
    
    # Header
    st.markdown('<h1 class="main-header">🎓 Student Dropout Risk Predictor</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load model
    model_package = load_model()
    if model_package is None:
        st.error("Could not load the trained model. Please ensure the model file exists.")
        return
    
    model = model_package['model']
    scaler = model_package['scaler']
    feature_names = model_package['feature_names']
    model_name = model_package['model_name']
    results_df = model_package['results']
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page:", 
                               ["Single Student Prediction", "Batch Prediction", "Model Performance", "About"])
    
    if page == "Single Student Prediction":
        single_student_prediction(model, scaler, feature_names, model_name)
    elif page == "Batch Prediction":
        batch_prediction(model, scaler, feature_names, model_name)
    elif page == "Model Performance":
        model_performance(results_df, model_name)
    elif page == "About":
        about_page()

def single_student_prediction(model, scaler, feature_names, model_name):
    """Single student prediction interface."""
    st.header("📊 Single Student Risk Assessment")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Student Information")
        
        # Input fields
        student_id = st.text_input("Student ID", value="STU0001")
        attendance = st.slider("Attendance Percentage", 0.0, 100.0, 85.0, 0.1)
        quiz_score = st.slider("Quiz Average Score", 0.0, 100.0, 75.0, 0.1)
        assignments = st.slider("Assignment Submissions (out of 10)", 0, 10, 8)
        lms_logins = st.slider("LMS Logins", 0, 50, 20)
        prev_gpa = st.slider("Previous Semester GPA", 0.0, 4.0, 3.0, 0.01)
        
        # Prepare input data
        student_data = [attendance, quiz_score, assignments, lms_logins, prev_gpa]
        
        if st.button("Predict Risk", type="primary"):
            # Make prediction
            student_scaled = scaler.transform([student_data])
            probability = model.predict_proba(student_scaled)[0][1]
            prediction = model.predict(student_scaled)[0]
            
            risk_level, risk_icon = get_risk_level(probability)
            
            # Store results in session state
            st.session_state.prediction_results = {
                'student_id': student_id,
                'probability': probability,
                'prediction': prediction,
                'risk_level': risk_level,
                'risk_icon': risk_icon,
                'student_data': student_data
            }
    
    with col2:
        st.subheader("Risk Assessment Results")
        
        if 'prediction_results' in st.session_state:
            results = st.session_state.prediction_results
            
            # Display gauge chart
            gauge_fig = create_gauge_chart(results['probability'], f"Risk Probability for {results['student_id']}")
            st.plotly_chart(gauge_fig, use_container_width=True)
            
            # Risk level display
            risk_class = f"risk-{results['risk_level'].lower()}"
            st.markdown(f"""
            <div class="{risk_class}">
                <h3>{results['risk_icon']} Risk Level: {results['risk_level']}</h3>
                <p><strong>Probability:</strong> {results['probability']:.1%}</p>
                <p><strong>Prediction:</strong> {'At Risk' if results['prediction'] == 1 else 'Not At Risk'}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # SHAP explanation
            st.subheader("🔍 Feature Importance Explanation")
            shap_values = explain_prediction_shap(model, scaler, feature_names, results['student_data'])
            
            if shap_values is not None:
                # Create SHAP explanation chart
                shap_df = pd.DataFrame({
                    'Feature': feature_names,
                    'SHAP Value': shap_values,
                    'Feature Value': results['student_data']
                })
                shap_df = shap_df.sort_values('SHAP Value', key=abs, ascending=False)
                
                fig = px.bar(shap_df, x='SHAP Value', y='Feature', orientation='h',
                           title='Feature Contributions to Risk Prediction',
                           color='SHAP Value', color_continuous_scale='RdYlGn_r')
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                # Explanation text
                st.write("**How to interpret:**")
                st.write("- Positive values (red) increase the risk of dropout")
                st.write("- Negative values (green) decrease the risk of dropout")
                st.write("- Larger absolute values have more influence on the prediction")
        else:
            st.info("Enter student information and click 'Predict Risk' to see results.")

def batch_prediction(model, scaler, feature_names, model_name):
    """Batch prediction interface."""
    st.header("📁 Batch Student Risk Assessment")
    
    # File upload
    uploaded_file = st.file_uploader("Upload CSV file with student data", type=['csv'])
    
    # Sample data option
    if st.button("Use Sample Data"):
        sample_data = load_sample_data()
        if sample_data is not None:
            st.session_state.batch_data = sample_data
    
    # Load sample data button
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Load Sample Dataset"):
            sample_data = load_sample_data()
            if sample_data is not None:
                st.session_state.batch_data = sample_data.head(20)  # Show first 20 for demo
    
    # Process uploaded file
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state.batch_data = df
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
    
    # Display and process batch data
    if 'batch_data' in st.session_state:
        df = st.session_state.batch_data
        
        st.subheader("📋 Uploaded Data Preview")
        st.dataframe(df.head(10))
        
        if st.button("Generate Predictions", type="primary"):
            try:
                # Prepare features
                X = df[feature_names]
                
                # Handle missing values
                X_filled = X.fillna(X.median())
                
                # Scale features
                X_scaled = scaler.transform(X_filled)
                
                # Make predictions
                probabilities = model.predict_proba(X_scaled)[:, 1]
                predictions = model.predict(X_scaled)
                
                # Add results to dataframe
                results_df = df.copy()
                results_df['Risk_Probability'] = probabilities
                results_df['Risk_Prediction'] = predictions
                results_df['Risk_Level'] = [get_risk_level(p)[0] for p in probabilities]
                
                st.session_state.batch_results = results_df
                
            except Exception as e:
                st.error(f"Error generating predictions: {str(e)}")
    
    # Display batch results
    if 'batch_results' in st.session_state:
        results_df = st.session_state.batch_results
        
        st.subheader("📊 Prediction Results")
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        total_students = len(results_df)
        high_risk = len(results_df[results_df['Risk_Level'] == 'High'])
        medium_risk = len(results_df[results_df['Risk_Level'] == 'Medium'])
        low_risk = len(results_df[results_df['Risk_Level'] == 'Low'])
        
        col1.metric("Total Students", total_students)
        col2.metric("High Risk", high_risk, f"{high_risk/total_students:.1%}")
        col3.metric("Medium Risk", medium_risk, f"{medium_risk/total_students:.1%}")
        col4.metric("Low Risk", low_risk, f"{low_risk/total_students:.1%}")
        
        # Risk distribution chart
        risk_counts = results_df['Risk_Level'].value_counts()
        fig = px.pie(values=risk_counts.values, names=risk_counts.index,
                    title="Risk Level Distribution",
                    color_discrete_map={'High': 'red', 'Medium': 'orange', 'Low': 'green'})
        st.plotly_chart(fig, use_container_width=True)
        
        # Detailed results table
        st.subheader("📋 Detailed Results")
        
        # Filter options
        risk_filter = st.selectbox("Filter by Risk Level:", ["All", "High", "Medium", "Low"])
        
        if risk_filter != "All":
            filtered_df = results_df[results_df['Risk_Level'] == risk_filter]
        else:
            filtered_df = results_df
        
        # Display filtered results
        display_columns = ['Student_ID', 'Attendance_Percentage', 'Quiz_Average_Score', 
                          'Assignment_Submissions', 'LMS_Logins', 'Previous_Semester_GPA',
                          'Risk_Probability', 'Risk_Level']
        
        st.dataframe(filtered_df[display_columns].style.format({
            'Risk_Probability': '{:.1%}',
            'Attendance_Percentage': '{:.1f}%',
            'Quiz_Average_Score': '{:.1f}',
            'Previous_Semester_GPA': '{:.2f}'
        }))
        
        # Download results
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="Download Results as CSV",
            data=csv,
            file_name="student_risk_predictions.csv",
            mime="text/csv"
        )

def model_performance(results_df, model_name):
    """Display model performance metrics."""
    st.header("📈 Model Performance Dashboard")
    
    # Best model info
    st.subheader(f"🏆 Best Model: {model_name}")
    
    # Performance metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    best_row = results_df[results_df['Model'] == model_name].iloc[0]
    
    col1.metric("Accuracy", f"{best_row['Accuracy']:.3f}")
    col2.metric("Precision", f"{best_row['Precision']:.3f}")
    col3.metric("Recall", f"{best_row['Recall']:.3f}")
    col4.metric("F1-Score", f"{best_row['F1-Score']:.3f}")
    col5.metric("ROC-AUC", f"{best_row['ROC-AUC']:.3f}")
    
    # Model comparison chart
    st.subheader("📊 Model Comparison")
    
    # Melt the dataframe for plotting
    metrics_df = results_df.melt(id_vars=['Model'], 
                                value_vars=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
                                var_name='Metric', value_name='Score')
    
    fig = px.bar(metrics_df, x='Model', y='Score', color='Metric', barmode='group',
                title="Model Performance Comparison")
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed results table
    st.subheader("📋 Detailed Performance Metrics")
    st.dataframe(results_df.style.format({
        'Accuracy': '{:.4f}',
        'Precision': '{:.4f}',
        'Recall': '{:.4f}',
        'F1-Score': '{:.4f}',
        'ROC-AUC': '{:.4f}'
    }))
    
    # Feature importance (if available)
    st.subheader("🎯 Feature Importance")
    
    # Load sample data for feature analysis
    sample_data = load_sample_data()
    if sample_data is not None:
        feature_names = ['Attendance_Percentage', 'Quiz_Average_Score', 'Assignment_Submissions', 
                        'LMS_Logins', 'Previous_Semester_GPA']
        
        # Calculate correlation with target
        correlations = sample_data[feature_names + ['At_Risk']].corr()['At_Risk'].drop('At_Risk')
        correlations = correlations.abs().sort_values(ascending=True)
        
        fig = px.bar(x=correlations.values, y=correlations.index, orientation='h',
                    title="Feature Correlation with Risk (Absolute Values)")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

def about_page():
    """About page with project information."""
    st.header("ℹ️ About This Project")
    
    st.markdown("""
    ## 🎓 Student Dropout Risk Prediction System
    
    This machine learning application predicts the risk of student dropouts and course failures 
    based on key academic performance indicators.
    
    ### 📊 Features Used for Prediction:
    - **Attendance Percentage**: Student's class attendance rate
    - **Quiz Average Score**: Average performance on quizzes
    - **Assignment Submissions**: Number of assignments submitted (out of 10)
    - **LMS Logins**: Frequency of Learning Management System access
    - **Previous Semester GPA**: Academic performance from previous semester
    
    ### 🤖 Machine Learning Models:
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - XGBoost
    
    ### 📈 Model Evaluation Metrics:
    - **Accuracy**: Overall correctness of predictions
    - **Precision**: Proportion of predicted at-risk students who are actually at-risk
    - **Recall**: Proportion of actual at-risk students correctly identified
    - **F1-Score**: Harmonic mean of precision and recall
    - **ROC-AUC**: Area under the receiver operating characteristic curve
    
    ### 🔍 Interpretability:
    The system uses SHAP (SHapley Additive exPlanations) to provide clear explanations 
    for each prediction, helping educators understand why a student is flagged as at-risk.
    
    ### 🎯 Applications:
    - **Early Warning System**: Identify at-risk students before they drop out
    - **Academic Intervention**: Provide targeted support to struggling students
    - **Resource Allocation**: Optimize counseling and tutoring resources
    - **Policy Making**: Data-driven decisions for educational improvements
    
    ### 🛠️ Technology Stack:
    - **Python**: Core programming language
    - **Streamlit**: Web application framework
    - **Scikit-learn**: Machine learning library
    - **XGBoost**: Gradient boosting framework
    - **SHAP**: Model interpretability
    - **Plotly**: Interactive visualizations
    
    ### 📝 How to Use:
    1. **Single Student**: Enter individual student data for immediate risk assessment
    2. **Batch Prediction**: Upload CSV files for multiple student predictions
    3. **Model Performance**: View detailed performance metrics and comparisons
    
    ### ⚠️ Important Notes:
    - This is a demonstration system using synthetic data
    - Real-world deployment requires careful validation and ethical considerations
    - Predictions should supplement, not replace, human judgment in educational decisions
    
    ---
    
    **Developed for Educational Data Mining and Machine Learning Research**
    """)

if __name__ == "__main__":
    main()
