"""
Model Evaluation and Reporting Module
Comprehensive model evaluation and visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os


class ModelEvaluator:
    """
    Comprehensive model evaluation and reporting
    """
    
    def __init__(self, output_dir='visuals'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_style("whitegrid")
    
    def plot_predictions_vs_actual(self, y_true, y_pred, model_name, save=True):
        """
        Plot actual vs predicted values
        
        Parameters:
        -----------
        y_true : array-like
            Actual values
        y_pred : array-like
            Predicted values
        model_name : str
            Name of the model
        save : bool
            Whether to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Scatter plot
        axes[0].scatter(y_true, y_pred, alpha=0.6, s=30)
        axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()],
                     'r--', lw=2, label='Perfect Prediction')
        axes[0].set_xlabel('Actual Values')
        axes[0].set_ylabel('Predicted Values')
        axes[0].set_title(f'{model_name}: Actual vs Predicted', fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Residuals plot
        residuals = y_true - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.6, s=30)
        axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Predicted Values')
        axes[1].set_ylabel('Residuals')
        axes[1].set_title(f'{model_name}: Residual Plot', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filename = f'08_{model_name.lower().replace(" ", "_")}_predictions.png'
            plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
            print(f"✓ {model_name} prediction plot saved")
        
        plt.close()
    
    def plot_residual_distribution(self, y_true, y_pred, model_name, save=True):
        """
        Plot residual distribution
        
        Parameters:
        -----------
        y_true : array-like
            Actual values
        y_pred : array-like
            Predicted values
        model_name : str
            Name of the model
        save : bool
            Whether to save the plot
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Residuals')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title(f'{model_name}: Residual Distribution', fontweight='bold')
        axes[0].axvline(x=0, color='r', linestyle='--', lw=2)
        
        # Q-Q plot approximation
        axes[1].boxplot(residuals)
        axes[1].set_ylabel('Residuals')
        axes[1].set_title(f'{model_name}: Residual Boxplot', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filename = f'09_{model_name.lower().replace(" ", "_")}_residuals.png'
            plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
            print(f"✓ {model_name} residual plot saved")
        
        plt.close()
    
    def plot_model_comparison(self, results_df, save=True):
        """
        Plot model comparison
        
        Parameters:
        -----------
        results_df : pd.DataFrame
            Results dataframe from ModelTrainer
        save : bool
            Whether to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Test RMSE
        results_df['test_rmse'].sort_values().plot(kind='barh', ax=axes[0, 0], color='skyblue')
        axes[0, 0].set_xlabel('RMSE')
        axes[0, 0].set_title('Test RMSE by Model', fontweight='bold')
        axes[0, 0].invert_yaxis()
        
        # Test R²
        results_df['test_r2'].sort_values(ascending=False).plot(kind='barh', ax=axes[0, 1], color='lightgreen')
        axes[0, 1].set_xlabel('R² Score')
        axes[0, 1].set_title('Test R² by Model', fontweight='bold')
        axes[0, 1].invert_yaxis()
        
        # Train vs Test RMSE
        x_pos = np.arange(len(results_df))
        width = 0.35
        axes[1, 0].bar(x_pos - width/2, results_df['train_rmse'], width, label='Train', alpha=0.8)
        axes[1, 0].bar(x_pos + width/2, results_df['test_rmse'], width, label='Test', alpha=0.8)
        axes[1, 0].set_ylabel('RMSE')
        axes[1, 0].set_title('Train vs Test RMSE', fontweight='bold')
        axes[1, 0].set_xticks(x_pos)
        axes[1, 0].set_xticklabels(results_df.index, rotation=45, ha='right')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # CV Scores
        axes[1, 1].errorbar(range(len(results_df)), results_df['cv_mean'], 
                           yerr=results_df['cv_std'], fmt='o', capsize=5, capthick=2)
        axes[1, 1].set_ylabel('Cross-Validation R² Score')
        axes[1, 1].set_title('CV Score by Model', fontweight='bold')
        axes[1, 1].set_xticks(range(len(results_df)))
        axes[1, 1].set_xticklabels(results_df.index, rotation=45, ha='right')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.output_dir, '10_model_comparison.png'), dpi=300)
            print("✓ Model comparison plot saved")
        
        plt.close()
    
    def plot_feature_importance(self, model, feature_names, model_name, top_n=15, save=True):
        """
        Plot feature importance
        
        Parameters:
        -----------
        model : sklearn model
            Trained model with feature_importances_ attribute
        feature_names : list
            Names of features
        model_name : str
            Name of the model
        top_n : int
            Number of top features to display
        save : bool
            Whether to save the plot
        """
        if not hasattr(model, 'feature_importances_'):
            print(f"Model {model_name} does not have feature_importances_")
            return
        
        importances = model.feature_importances_
        indices = np.argsort(importances)[-top_n:]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(range(len(indices)), importances[indices], edgecolor='black', alpha=0.8)
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel('Feature Importance')
        ax.set_title(f'{model_name}: Top {top_n} Feature Importance', fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            filename = f'11_{model_name.lower().replace(" ", "_")}_feature_importance.png'
            plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
            print(f"✓ {model_name} feature importance plot saved")
        
        plt.close()
    
    def generate_evaluation_report(self, y_true, y_pred, model_name):
        """
        Generate detailed evaluation report
        
        Parameters:
        -----------
        y_true : array-like
            Actual values
        y_pred : array-like
            Predicted values
        model_name : str
            Name of the model
        
        Returns:
        --------
        dict
            Evaluation metrics
        """
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # Additional metrics
        residuals = y_true - y_pred
        mean_residual = np.mean(residuals)
        std_residual = np.std(residuals)
        
        report = {
            'Model': model_name,
            'RMSE': rmse,
            'MAE': mae,
            'R² Score': r2,
            'Mean Residual': mean_residual,
            'Std Residual': std_residual,
            'Min Actual': y_true.min(),
            'Max Actual': y_true.max(),
            'Min Predicted': y_pred.min(),
            'Max Predicted': y_pred.max()
        }
        
        return report
    
    def create_comprehensive_report(self, trainer):
        """
        Create comprehensive evaluation report for all models
        
        Parameters:
        -----------
        trainer : ModelTrainer
            Trained model trainer object
        """
        print("\n" + "="*60)
        print("COMPREHENSIVE MODEL EVALUATION REPORT")
        print("="*60)
        
        results_df = trainer.get_results_dataframe()
        print("\nModel Performance Summary:")
        print(results_df.to_string())
        
        # Generate plots
        self.plot_model_comparison(results_df)
        
        # Best model analysis
        best_model_name = results_df.index[0]
        best_model = trainer.models[best_model_name]
        y_pred_best = trainer.results[best_model_name]['predictions']
        
        print(f"\n\n{'='*60}")
        print(f"BEST MODEL: {best_model_name}")
        print(f"{'='*60}")
        
        self.plot_predictions_vs_actual(trainer.y_test, y_pred_best, best_model_name)
        self.plot_residual_distribution(trainer.y_test, y_pred_best, best_model_name)
        
        # Feature importance
        if hasattr(best_model, 'feature_importances_'):
            self.plot_feature_importance(best_model, trainer.X_test.columns.tolist(), 
                                        best_model_name, top_n=15)
        
        # Generate report
        report = self.generate_evaluation_report(trainer.y_test, y_pred_best, best_model_name)
        
        print("\nDetailed Metrics:")
        for key, value in report.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
        
        print("\n" + "="*60)
        print(f"✓ All visualizations saved to '{self.output_dir}' directory")
        print("="*60)


def create_business_insights(trainer, best_model_name):
    """
    Generate business insights from model results
    
    Parameters:
    -----------
    trainer : ModelTrainer
        Trained model trainer object
    best_model_name : str
        Name of the best model
    
    Returns:
    --------
    str
        Business insights text
    """
    results = trainer.results[best_model_name]
    
    insights = f"""
=== BUSINESS INSIGHTS & RECOMMENDATIONS ===

1. MODEL PERFORMANCE
   - Test R² Score: {results['test_r2']:.4f}
   - Test RMSE: ${results['test_rmse']:.2f}
   - Test MAE: ${results['test_mae']:.2f}
   - Cross-validation Score: {results['cv_mean']:.4f} (±{results['cv_std']:.4f})

2. INTERPRETATION
   - The model explains {results['test_r2']*100:.2f}% of variance in target variable
   - Average prediction error: ${results['test_mae']:.2f}
   - Model is {'overfitting' if results['train_r2'] - results['test_r2'] > 0.05 else 'well-generalized'}

3. RECOMMENDATIONS
   - Deployment Readiness: {'Ready for production' if results['test_r2'] > 0.7 else 'Requires further optimization'}
   - Model Selection: {best_model_name} is recommended based on test performance
   - Regular monitoring recommended to ensure model performance stability

4. NEXT STEPS
   - Deploy model for real-world predictions
   - Set up monitoring dashboard to track predictions
   - Collect feedback and retrain model periodically
   - Implement CI/CD pipeline for model updates
"""
    return insights


if __name__ == "__main__":
    from data_generator import generate_housing_dataset
    from preprocessing import DataPreprocessor
    from feature_engineering import apply_feature_engineering
    from model_training import ModelTrainer
    
    # Complete pipeline
    df = generate_housing_dataset(n_samples=1000)
    
    preprocessor = DataPreprocessor()
    X, y = preprocessor.fit_transform(df, target_column='price')
    
    X_engineered, _ = apply_feature_engineering(X, y)
    
    trainer = ModelTrainer()
    trainer.prepare_data(X_engineered, y)
    trainer.train_all_models()
    
    # Evaluate models
    evaluator = ModelEvaluator()
    evaluator.create_comprehensive_report(trainer)
    
    best_name, _ = trainer.get_best_model()
    insights = create_business_insights(trainer, best_name)
    print(insights)
