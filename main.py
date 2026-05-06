"""
Main Orchestration Script
Runs the complete predictive modeling pipeline
"""

import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_generator import generate_housing_dataset, save_dataset
from src.preprocessing import DataPreprocessor
from src.eda import EDAAnalyzer
from src.feature_engineering import apply_feature_engineering
from src.model_training import ModelTrainer
from src.evaluation import ModelEvaluator, create_business_insights
from src.utils import ModelSerializer, ReportGenerator, print_section, print_subsection


def main():
    """
    Main pipeline execution
    """
    
    print_section("PREDICTIVE MODELING PROJECT")
    print("Housing Price Prediction with Machine Learning")
    
    # ==================== STEP 1: DATA GENERATION ====================
    print_section("STEP 1: DATA GENERATION")
    print("\nGenerating synthetic housing dataset...")
    
    df = generate_housing_dataset(n_samples=1000, random_state=42)
    data_path = 'data/housing_data.csv'
    save_dataset(df, data_path)
    
    # ==================== STEP 2: DATA PREPROCESSING ====================
    print_section("STEP 2: DATA PREPROCESSING")
    
    preprocessor = DataPreprocessor()
    X, y = preprocessor.fit_transform(df, target_column='price')
    
    # Save preprocessing objects
    ModelSerializer.save_preprocessing_objects(
        preprocessor, 
        'models/preprocessor.pkl'
    )
    
    # ==================== STEP 3: EXPLORATORY DATA ANALYSIS ====================
    print_section("STEP 3: EXPLORATORY DATA ANALYSIS")
    
    analyzer = EDAAnalyzer(output_dir='visuals')
    analyzer.run_full_eda(df, target_col='price')
    
    # ==================== STEP 4: FEATURE ENGINEERING ====================
    print_section("STEP 4: FEATURE ENGINEERING")
    
    X_engineered, engineer = apply_feature_engineering(X, y)
    print(f"\nEngineered dataset shape: {X_engineered.shape}")
    
    # ==================== STEP 5: MODEL TRAINING ====================
    print_section("STEP 5: MODEL TRAINING & HYPERPARAMETER TUNING")
    
    trainer = ModelTrainer(random_state=42)
    trainer.prepare_data(X_engineered, y, test_size=0.2)
    trainer.train_all_models()
    trainer.print_summary()
    
    # ==================== STEP 6: MODEL EVALUATION ====================
    print_section("STEP 6: MODEL EVALUATION & ANALYSIS")
    
    evaluator = ModelEvaluator(output_dir='visuals')
    evaluator.create_comprehensive_report(trainer)
    
    # ==================== STEP 7: SAVE BEST MODEL ====================
    print_section("STEP 7: SAVING BEST MODEL")
    
    best_model_name, best_model = trainer.get_best_model()
    model_path = f'models/best_model_{best_model_name.lower().replace(" ", "_")}.pkl'
    ModelSerializer.save_model(best_model, model_path)
    
    # ==================== STEP 8: GENERATE REPORTS ====================
    print_section("STEP 8: GENERATING REPORTS")
    
    os.makedirs('reports', exist_ok=True)
    ReportGenerator.generate_text_report(trainer, evaluator)
    ReportGenerator.generate_json_report(trainer)
    
    # ==================== STEP 9: BUSINESS INSIGHTS ====================
    print_section("STEP 9: BUSINESS INSIGHTS & RECOMMENDATIONS")
    
    insights = create_business_insights(trainer, best_model_name)
    print(insights)
    
    # Save insights
    with open('reports/business_insights.txt', 'w') as f:
        f.write(insights)
    print("\n✓ Insights saved to reports/business_insights.txt")
    
    # ==================== FINAL SUMMARY ====================
    print_section("PIPELINE EXECUTION COMPLETE")
    print(f"""
    ✓ Dataset: {X_engineered.shape[0]} samples, {X_engineered.shape[1]} features
    ✓ Best Model: {best_model_name}
    ✓ Test R² Score: {trainer.results[best_model_name]['test_r2']:.4f}
    ✓ Test RMSE: ${trainer.results[best_model_name]['test_rmse']:.2f}
    
    Output Directory Structure:
    ├── data/                 (Input data)
    ├── models/               (Trained models and preprocessor)
    ├── visuals/              (Visualizations and plots)
    ├── reports/              (Analysis reports)
    └── notebooks/            (Jupyter notebooks)
    """)
    
    print("="*70)
    print("Pipeline execution completed successfully!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
