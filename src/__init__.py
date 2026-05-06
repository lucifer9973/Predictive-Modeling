"""
Predictive Modeling Project
Complete ML pipeline for housing price prediction
"""

__version__ = "1.0.0"
__author__ = "Data Science Team"

from .data_generator import generate_housing_dataset, save_dataset
from .preprocessing import DataPreprocessor
from .eda import EDAAnalyzer
from .feature_engineering import FeatureEngineer, apply_feature_engineering
from .model_training import ModelTrainer
from .evaluation import ModelEvaluator, create_business_insights
from .utils import ModelSerializer, ReportGenerator, DataValidator

__all__ = [
    'generate_housing_dataset',
    'save_dataset',
    'DataPreprocessor',
    'EDAAnalyzer',
    'FeatureEngineer',
    'apply_feature_engineering',
    'ModelTrainer',
    'ModelEvaluator',
    'create_business_insights',
    'ModelSerializer',
    'ReportGenerator',
    'DataValidator'
]
