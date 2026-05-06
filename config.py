"""
Setup and Configuration File
Contains configuration parameters for the project
"""

import os
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent

# Data configuration
DATA_CONFIG = {
    'n_samples': 1000,
    'test_size': 0.2,
    'random_state': 42,
    'missing_rate': 0.05,
    'data_path': PROJECT_ROOT / 'data' / 'housing_data.csv'
}

# Preprocessing configuration
PREPROCESSING_CONFIG = {
    'outlier_threshold': 1.5,  # IQR multiplier
    'scaling_method': 'standard',
    'imputation_strategy': 'median',
    'categorical_encoding': 'label'
}

# Feature engineering configuration
FEATURE_ENGINEERING_CONFIG = {
    'multicollinearity_threshold': 0.95,
    'feature_selection_method': 'kbest',
    'n_features_to_select': 15,
    'create_polynomial_features': False,
    'polynomial_degree': 2
}

# Model training configuration
MODEL_CONFIG = {
    'random_state': 42,
    'cv_folds': 5,
    'test_size': 0.2,
    'models_to_train': [
        'Linear Regression',
        'Ridge Regression',
        'Lasso Regression',
        'Decision Tree',
        'Random Forest',
        'Gradient Boosting',
        'XGBoost'
    ]
}

# Hyperparameter tuning configuration
TUNING_CONFIG = {
    'ridge': {
        'alpha': [0.1, 1, 10, 100]
    },
    'lasso': {
        'alpha': [0.001, 0.01, 0.1, 1]
    },
    'decision_tree': {
        'max_depth': [5, 10, 15, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    'random_forest': {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 15, 20, None],
        'min_samples_split': [2, 5],
        'max_features': ['sqrt', 'log2']
    },
    'gradient_boosting': {
        'n_estimators': [100, 200],
        'learning_rate': [0.01, 0.1],
        'max_depth': [3, 5, 7]
    },
    'xgboost': {
        'n_estimators': [100, 200],
        'learning_rate': [0.01, 0.1],
        'max_depth': [3, 5, 7]
    }
}

# Directory configuration
DIRECTORIES = {
    'data': PROJECT_ROOT / 'data',
    'notebooks': PROJECT_ROOT / 'notebooks',
    'src': PROJECT_ROOT / 'src',
    'models': PROJECT_ROOT / 'models',
    'visuals': PROJECT_ROOT / 'visuals',
    'app': PROJECT_ROOT / 'app',
    'reports': PROJECT_ROOT / 'reports'
}

# API configuration
API_CONFIG = {
    'host': '0.0.0.0',
    'port': 5000,
    'debug': False,
    'threaded': True
}

# Streamlit configuration
STREAMLIT_CONFIG = {
    'host': '0.0.0.0',
    'port': 8501,
    'theme': 'light',
    'page_icon': '🏠'
}

# Evaluation metrics
EVALUATION_METRICS = {
    'regression': ['rmse', 'mae', 'r2', 'cv_score'],
    'classification': ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
}

# Logging configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': PROJECT_ROOT / 'logs' / 'project.log'
}

# Performance thresholds
PERFORMANCE_THRESHOLDS = {
    'min_r2_score': 0.7,
    'max_rmse': 100000,
    'min_cv_score': 0.65
}

# Feature names (for reference)
FEATURE_NAMES = [
    'age', 'square_feet', 'bedrooms', 'bathrooms', 'garage_spaces',
    'pool', 'condition', 'neighborhood_score', 'lot_size',
    'construction_type', 'year_built', 'stories', 'parking_type',
    'proximity_to_highway', 'school_rating'
]

# Target variable
TARGET_VARIABLE = 'price'

def get_config(key, default=None):
    """Get configuration value by key"""
    configs = {
        'data': DATA_CONFIG,
        'preprocessing': PREPROCESSING_CONFIG,
        'feature_engineering': FEATURE_ENGINEERING_CONFIG,
        'model': MODEL_CONFIG,
        'tuning': TUNING_CONFIG,
        'directories': DIRECTORIES,
        'api': API_CONFIG,
        'streamlit': STREAMLIT_CONFIG,
        'metrics': EVALUATION_METRICS,
        'logging': LOGGING_CONFIG,
        'thresholds': PERFORMANCE_THRESHOLDS
    }
    
    if key in configs:
        return configs[key]
    return default

def create_directories():
    """Create all required directories"""
    for name, path in DIRECTORIES.items():
        path.mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {name}")

if __name__ == "__main__":
    print("Project Configuration")
    print("=" * 60)
    
    print("\nData Configuration:")
    for key, value in DATA_CONFIG.items():
        print(f"  {key}: {value}")
    
    print("\nModel Configuration:")
    for key, value in MODEL_CONFIG.items():
        print(f"  {key}: {value}")
    
    print("\nDirectories:")
    for name, path in DIRECTORIES.items():
        print(f"  {name}: {path}")
    
    print("\nCreating directories...")
    create_directories()
