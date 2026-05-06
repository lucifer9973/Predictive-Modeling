"""
Utility Functions Module
Common utilities and helper functions
"""

import pickle
import json
import os
from datetime import datetime
import pandas as pd
import numpy as np


class ModelSerializer:
    """
    Save and load trained models
    """
    
    @staticmethod
    def save_model(model, filepath):
        """
        Save model to pickle file
        
        Parameters:
        -----------
        model : sklearn model
            Trained model
        filepath : str
            Path to save model
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        print(f"✓ Model saved to {filepath}")
    
    @staticmethod
    def load_model(filepath):
        """
        Load model from pickle file
        
        Parameters:
        -----------
        filepath : str
            Path to load model from
        
        Returns:
        --------
        sklearn model
            Loaded model
        """
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        print(f"✓ Model loaded from {filepath}")
        return model
    
    @staticmethod
    def save_preprocessing_objects(preprocessor, filepath):
        """
        Save preprocessing objects
        
        Parameters:
        -----------
        preprocessor : DataPreprocessor
            Fitted preprocessor object
        filepath : str
            Path to save objects
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(preprocessor, f)
        print(f"✓ Preprocessing objects saved to {filepath}")
    
    @staticmethod
    def load_preprocessing_objects(filepath):
        """
        Load preprocessing objects
        
        Parameters:
        -----------
        filepath : str
            Path to load objects from
        
        Returns:
        --------
        DataPreprocessor
            Loaded preprocessor object
        """
        with open(filepath, 'rb') as f:
            preprocessor = pickle.load(f)
        print(f"✓ Preprocessing objects loaded from {filepath}")
        return preprocessor


class ReportGenerator:
    """
    Generate analysis reports
    """
    
    @staticmethod
    def generate_text_report(trainer, evaluator, output_file='reports/analysis_report.txt'):
        """
        Generate text report of analysis
        
        Parameters:
        -----------
        trainer : ModelTrainer
            Trained model trainer
        evaluator : ModelEvaluator
            Model evaluator
        output_file : str
            Output file path
        """
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        with open(output_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("PREDICTIVE MODELING PROJECT - ANALYSIS REPORT\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Model Results
            f.write("MODEL PERFORMANCE SUMMARY\n")
            f.write("-"*70 + "\n")
            results_df = trainer.get_results_dataframe()
            f.write(results_df.to_string())
            f.write("\n\n")
            
            # Best Model
            best_model_name = results_df.index[0]
            best_results = trainer.results[best_model_name]
            
            f.write(f"BEST MODEL: {best_model_name}\n")
            f.write("-"*70 + "\n")
            f.write(f"Test R² Score: {best_results['test_r2']:.4f}\n")
            f.write(f"Test RMSE: ${best_results['test_rmse']:.2f}\n")
            f.write(f"Test MAE: ${best_results['test_mae']:.2f}\n")
            f.write(f"Cross-validation Score: {best_results['cv_mean']:.4f} (±{best_results['cv_std']:.4f})\n\n")
        
        print(f"✓ Report saved to {output_file}")
    
    @staticmethod
    def generate_json_report(trainer, output_file='reports/results.json'):
        """
        Generate JSON report
        
        Parameters:
        -----------
        trainer : ModelTrainer
            Trained model trainer
        output_file : str
            Output file path
        """
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        results_df = trainer.get_results_dataframe()
        results_dict = results_df.round(4).to_dict()
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'model_results': results_dict,
            'best_model': results_df.index[0]
        }
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"✓ JSON report saved to {output_file}")


class DataValidator:
    """
    Validate data and predictions
    """
    
    @staticmethod
    def validate_input(X, expected_features):
        """
        Validate input data
        
        Parameters:
        -----------
        X : pd.DataFrame
            Input data
        expected_features : list
            Expected feature names
        
        Returns:
        --------
        bool
            True if valid, False otherwise
        """
        missing_features = set(expected_features) - set(X.columns)
        if missing_features:
            print(f"Error: Missing features: {missing_features}")
            return False
        
        extra_features = set(X.columns) - set(expected_features)
        if extra_features:
            print(f"Warning: Extra features found: {extra_features}")
        
        return True
    
    @staticmethod
    def validate_predictions(y_pred):
        """
        Validate predictions
        
        Parameters:
        -----------
        y_pred : array-like
            Predictions
        
        Returns:
        --------
        bool
            True if valid, False otherwise
        """
        if np.any(np.isnan(y_pred)):
            print("Error: NaN values in predictions")
            return False
        
        if np.any(np.isinf(y_pred)):
            print("Error: Infinite values in predictions")
            return False
        
        return True


def print_section(title):
    """Print formatted section header"""
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)


def print_subsection(title):
    """Print formatted subsection header"""
    print(f"\n{title}")
    print("-"*70)


if __name__ == "__main__":
    print("Utilities module loaded successfully")
