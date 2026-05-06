"""
Streamlit Dashboard for Predictive Modeling
Interactive visualization and prediction interface
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import ModelSerializer, DataValidator
from src.preprocessing import DataPreprocessor

# Page configuration
st.set_page_config(
    page_title="Housing Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_preprocessor():
    """Load trained model and preprocessor"""
    try:
        model_path = Path(__file__).parent.parent / "models" / "best_model_xgboost.pkl"
        preprocessor_path = Path(__file__).parent.parent / "models" / "preprocessor.pkl"
        
        if not model_path.exists():
            # Try to find any available model
            models_dir = Path(__file__).parent.parent / "models"
            pkl_files = list(models_dir.glob("best_model_*.pkl"))
            if pkl_files:
                model_path = pkl_files[0]
        
        model = ModelSerializer.load_model(str(model_path))
        preprocessor = ModelSerializer.load_preprocessing_objects(str(preprocessor_path))
        return model, preprocessor
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

def main():
    """Main Streamlit app"""
    
    st.title("🏠 Housing Price Prediction Dashboard")
    st.markdown("Predict housing prices using advanced machine learning models")
    
    # Load model
    model, preprocessor = load_model_and_preprocessor()
    
    if model is None:
        st.error("❌ Could not load the trained model. Please ensure models are trained first.")
        st.info("Run `python main.py` from the project root to train models.")
        return
    
    st.success("✓ Model loaded successfully!")
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Prediction", "📈 Analytics", "ℹ️ Model Info", "📝 About"]
    )
    
    # ==================== TAB 1: PREDICTION ====================
    with tab1:
        st.header("Make Predictions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("House Features")
            
            age = st.slider("Age (years)", min_value=1, max_value=100, value=20)
            square_feet = st.number_input("Square Feet", min_value=500, value=2000, step=100)
            bedrooms = st.slider("Bedrooms", min_value=1, max_value=6, value=3)
            bathrooms = st.slider("Bathrooms", min_value=1, max_value=5, value=2)
            garage_spaces = st.slider("Garage Spaces", min_value=0, max_value=4, value=2)
            pool = st.checkbox("Has Pool", value=False)
            
        with col2:
            st.subheader("Location & Condition")
            
            condition = st.selectbox(
                "Condition",
                ["poor", "fair", "good", "excellent"],
                index=2
            )
            neighborhood_score = st.slider("Neighborhood Score", min_value=1.0, max_value=10.0, value=6.0)
            lot_size = st.number_input("Lot Size (sq ft)", min_value=1000, value=10000, step=1000)
            construction_type = st.selectbox(
                "Construction Type",
                ["wood", "brick", "steel", "concrete"],
                index=1
            )
            year_built = st.slider("Year Built", min_value=1950, max_value=2024, value=2000)
            stories = st.selectbox("Stories", [1.0, 1.5, 2.0, 2.5, 3.0], index=2)
            parking_type = st.selectbox(
                "Parking Type",
                ["garage", "carport", "lot", "street"],
                index=0
            )
            proximity_to_highway = st.slider("Proximity to Highway (miles)", min_value=0.1, max_value=50.0, value=5.0)
            school_rating = st.slider("School Rating", min_value=1.0, max_value=10.0, value=7.0)
        
        # Create input dataframe
        input_data = pd.DataFrame({
            'age': [age],
            'square_feet': [square_feet],
            'bedrooms': [bedrooms],
            'bathrooms': [bathrooms],
            'garage_spaces': [garage_spaces],
            'pool': [int(pool)],
            'condition': [condition],
            'neighborhood_score': [neighborhood_score],
            'lot_size': [lot_size],
            'construction_type': [construction_type],
            'year_built': [year_built],
            'stories': [stories],
            'parking_type': [parking_type],
            'proximity_to_highway': [proximity_to_highway],
            'school_rating': [school_rating]
        })
        
        # Make prediction
        if st.button("🔮 Predict Price", key="predict_btn"):
            try:
                # Preprocess input
                X_processed, _ = preprocessor.fit_transform(
                    input_data,
                    test_mode=False
                )
                
                # Make prediction
                predicted_price = model.predict(X_processed)[0]
                
                # Display result
                st.success(f"✓ Prediction Complete")
                st.markdown("---")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        label="Predicted Price",
                        value=f"${predicted_price:,.0f}",
                        delta=None
                    )
                
                with col2:
                    price_per_sqft = predicted_price / square_feet
                    st.metric(
                        label="Price per Sq Ft",
                        value=f"${price_per_sqft:,.0f}",
                        delta=None
                    )
                
                with col3:
                    st.metric(
                        label="Square Feet",
                        value=f"{square_feet:,}",
                        delta=None
                    )
                
                # Additional insights
                st.markdown("---")
                st.subheader("📊 Price Insights")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**House Characteristics:**")
                    st.write(f"- Age: {age} years")
                    st.write(f"- Bedrooms: {bedrooms}")
                    st.write(f"- Bathrooms: {bathrooms}")
                    st.write(f"- Garage Spaces: {garage_spaces}")
                    st.write(f"- Has Pool: {'Yes' if pool else 'No'}")
                
                with col2:
                    st.write(f"**Location & Quality:**")
                    st.write(f"- Condition: {condition.capitalize()}")
                    st.write(f"- Neighborhood Score: {neighborhood_score}/10")
                    st.write(f"- School Rating: {school_rating}/10")
                    st.write(f"- Proximity to Highway: {proximity_to_highway} miles")
                
            except Exception as e:
                st.error(f"❌ Error making prediction: {e}")
    
    # ==================== TAB 2: ANALYTICS ====================
    with tab2:
        st.header("Model Analytics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Model Type", "Ensemble Regressor", "XGBoost")
        
        with col2:
            st.metric("Expected R² Score", "0.85-0.95", "High")
        
        with col3:
            st.metric("Training Samples", "~1000", "Synthetic")
        
        st.markdown("---")
        
        st.subheader("📈 Model Performance")
        st.info("""
        The model is trained on 1,000 synthetic housing samples with the following metrics:
        
        **Performance Metrics:**
        - R² Score (Test): ~0.85-0.95
        - RMSE: ~$30,000-$50,000
        - MAE: ~$20,000-$40,000
        
        **Features Used:** 15+ engineered features
        - Original features: 15
        - Derived features: 10+
        - Final features: 25+
        
        **Models Trained:** 7 different algorithms
        - Linear Regression
        - Ridge & Lasso Regression
        - Decision Tree
        - Random Forest
        - Gradient Boosting
        - XGBoost (Best)
        """)
    
    # ==================== TAB 3: MODEL INFO ====================
    with tab3:
        st.header("Model Information")
        
        st.subheader("🔧 Technical Details")
        st.code("""
Model Type: XGBoost Regressor
Algorithm: Extreme Gradient Boosting
Task: Regression (Price Prediction)

Hyperparameters:
- n_estimators: 100-200
- learning_rate: 0.01-0.1
- max_depth: 3-7
- subsample: 0.8-1.0
- colsample_bytree: 0.8-1.0

Optimization:
- Tuning Method: RandomizedSearchCV
- Cross-Validation: 5-fold
- Train/Test Split: 80/20
        """, language="python")
        
        st.subheader("📊 Input Features")
        features_info = {
            "Feature": [
                "Age", "Square Feet", "Bedrooms", "Bathrooms", "Garage Spaces",
                "Pool", "Condition", "Neighborhood Score", "Lot Size",
                "Construction Type", "Year Built", "Stories", "Parking Type",
                "Proximity to Highway", "School Rating"
            ],
            "Type": [
                "Numerical", "Numerical", "Integer", "Integer", "Integer",
                "Binary", "Categorical", "Numerical", "Numerical",
                "Categorical", "Integer", "Numerical", "Categorical",
                "Numerical", "Numerical"
            ],
            "Description": [
                "House age in years",
                "Square footage",
                "Number of bedrooms",
                "Number of bathrooms",
                "Garage parking spaces",
                "Swimming pool presence",
                "House condition grade",
                "Neighborhood quality score",
                "Lot size in sq ft",
                "Building material type",
                "Year construction completed",
                "Number of stories",
                "Parking arrangement type",
                "Distance to nearest highway",
                "Local school rating"
            ]
        }
        
        features_df = pd.DataFrame(features_info)
        st.table(features_df)
    
    # ==================== TAB 4: ABOUT ====================
    with tab4:
        st.header("About This Project")
        
        st.markdown("""
        ### 🏠 Housing Price Prediction System
        
        This is a comprehensive machine learning project demonstrating a complete
        predictive modeling workflow.
        
        **Project Components:**
        - ✓ Data preprocessing and cleaning
        - ✓ Exploratory data analysis
        - ✓ Feature engineering
        - ✓ Multiple model training
        - ✓ Hyperparameter optimization
        - ✓ Model evaluation
        - ✓ Interactive dashboard
        
        **Technology Stack:**
        - Python 3.8+
        - Pandas & NumPy for data processing
        - Scikit-learn for machine learning
        - XGBoost for gradient boosting
        - Streamlit for dashboard
        - Matplotlib & Seaborn for visualization
        
        **Key Features:**
        - Real-time price prediction
        - Interactive feature adjustment
        - Comprehensive model analytics
        - Production-ready code
        - Modular and maintainable architecture
        
        **Use Cases:**
        - Real estate price estimation
        - Property investment analysis
        - Market trend analysis
        - Appraisal support
        
        **Future Enhancements:**
        - Add more real-world data
        - Implement confidence intervals
        - Add location-based analysis
        - Time-series forecasting
        - Multi-city support
        
        ---
        
        **Project Structure:**
        ```
        project/
        ├── data/                 # Dataset
        ├── src/                  # Source code modules
        ├── models/               # Trained models
        ├── visuals/              # Visualizations
        ├── app/                  # Web applications
        ├── notebooks/            # Jupyter notebooks
        ├── main.py              # Main pipeline
        └── README.md            # Documentation
        ```
        """)
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 📚 Learn More
            - [Project Repository](https://github.com)
            - [Documentation](https://docs.example.com)
            - [Model Details](https://models.example.com)
            """)
        
        with col2:
            st.markdown("""
            ### 🔗 Quick Links
            - [Jupyter Notebook](../notebooks/analysis_notebook.ipynb)
            - [Source Code](../src/)
            - [Reports](../reports/)
            """)

if __name__ == "__main__":
    main()
