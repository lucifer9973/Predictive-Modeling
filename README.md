# Predictive Modeling Project - Housing Price Prediction

A comprehensive end-to-end machine learning pipeline for predicting housing prices using Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, and XGBoost.

## 📋 Project Overview

This project demonstrates a complete machine learning workflow including:
- Data generation and exploration
- Comprehensive data preprocessing
- Exploratory Data Analysis (EDA)
- Advanced feature engineering
- Multiple model building and comparison
- Hyperparameter optimization
- Model evaluation and visualization
- Business insights and recommendations
- Deployment-ready code structure

## 📁 Project Structure

```
project/
├── data/
│   └── housing_data.csv              # Generated synthetic dataset
│
├── src/
│   ├── __init__.py                   # Package initialization
│   ├── data_generator.py             # Dataset generation
│   ├── preprocessing.py              # Data cleaning and preprocessing
│   ├── eda.py                        # Exploratory Data Analysis
│   ├── feature_engineering.py        # Feature creation and selection
│   ├── model_training.py             # Model training and tuning
│   ├── evaluation.py                 # Model evaluation and visualization
│   └── utils.py                      # Utility functions
│
├── models/
│   ├── best_model_*.pkl              # Trained best model
│   └── preprocessor.pkl              # Fitted preprocessor
│
├── visuals/
│   ├── 01_correlation_heatmap.png
│   ├── 02_target_correlation.png
│   ├── 03_feature_distributions.png
│   ├── 04_target_distribution.png
│   ├── 05_categorical_distributions.png
│   ├── 06_feature_target_relationships.png
│   ├── 07_missing_data.png
│   ├── 08_predictions.png
│   ├── 09_residuals.png
│   ├── 10_model_comparison.png
│   └── 11_feature_importance.png
│
├── notebooks/
│   └── analysis_notebook.ipynb       # Complete analysis in Jupyter
│
├── reports/
│   ├── analysis_report.txt           # Text report
│   ├── results.json                  # JSON results
│   └── business_insights.txt         # Business recommendations
│
├── app/
│   ├── app.py                        # Streamlit dashboard
│   └── flask_app.py                  # Flask API
│
├── main.py                           # Main orchestration script
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
└── .gitignore                        # Git ignore file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd "PREDECTIVE MODELING"

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

Recommended Python version: 3.10-3.13 for best package compatibility.

### 2. Run Complete Pipeline

```bash
# Execute the entire pipeline
python main.py
```

This will:
- Generate synthetic dataset
- Perform preprocessing
- Run EDA analysis
- Engineer features
- Train all models
- Evaluate and compare models
- Save best model
- Generate reports and visualizations

### 3. Run Jupyter Notebook

```bash
# Start Jupyter
jupyter notebook

# Open notebooks/analysis_notebook.ipynb
```

## 📊 Models Included

The pipeline trains and compares the following models:

1. **Linear Regression** - Baseline model
2. **Ridge Regression** - L2 regularization with hyperparameter tuning
3. **Lasso Regression** - L1 regularization with feature selection
4. **Decision Tree** - Tree-based model with depth optimization
5. **Random Forest** - Ensemble learning with RandomizedSearchCV
6. **Gradient Boosting** - Sequential ensemble with hyperparameter tuning
7. **XGBoost** - Advanced gradient boosting with optimization

### Evaluation Metrics

**Regression Metrics:**
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R² Score
- Cross-validation scores

## 🔄 Pipeline Steps

### Step 1: Data Generation
- Generates 1,000 synthetic housing samples
- Features include: size, bedrooms, bathrooms, condition, location, etc.
- Realistic correlations and noise

### Step 2: Preprocessing
- Handles duplicate records
- Imputes missing values (median for numerical, mode for categorical)
- Detects and caps outliers using IQR method
- Encodes categorical variables
- Scales numerical features

### Step 3: EDA Analysis
- Generates summary statistics
- Creates correlation heatmaps
- Plots feature distributions
- Analyzes feature-target relationships
- Visualizes missing data patterns

### Step 4: Feature Engineering
- Creates 10+ derived features
- Performs feature selection using SelectKBest
- Handles multicollinearity
- Reduces feature dimensionality

### Step 5: Model Training
- Implements 7 different algorithms
- Performs GridSearchCV/RandomizedSearchCV
- Applies 5-fold cross-validation
- Measures training and test performance

### Step 6: Model Evaluation
- Compares all models
- Plots actual vs predicted values
- Analyzes residual distributions
- Extracts feature importance
- Generates comprehensive reports

### Step 7: Model Deployment
- Saves best model as pickle file
- Saves preprocessing objects
- Generates business insights

## 📈 Key Features

### ✅ Comprehensive Data Preprocessing
- Missing value handling
- Outlier detection and treatment
- Categorical encoding
- Feature scaling
- Data validation

### ✅ Advanced EDA
- 11+ visualization plots
- Statistical summaries
- Correlation analysis
- Distribution analysis
- Missing data visualization

### ✅ Sophisticated Feature Engineering
- Derived feature creation
- Feature selection
- Multicollinearity detection
- Feature importance ranking

### ✅ Model Optimization
- Hyperparameter tuning
- Cross-validation
- Ensemble methods
- Performance comparison

### ✅ Production-Ready Code
- Modular design
- Object-oriented architecture
- Error handling
- Comprehensive documentation
- Type hints
- Logging capabilities

## 🎯 Usage Examples

### Training Models Programmatically

```python
from src.data_generator import generate_housing_dataset
from src.preprocessing import DataPreprocessor
from src.feature_engineering import apply_feature_engineering
from src.model_training import ModelTrainer
from src.utils import ModelSerializer

# Generate data
df = generate_housing_dataset(n_samples=1000)

# Preprocess
preprocessor = DataPreprocessor()
X, y = preprocessor.fit_transform(df, target_column='price')

# Feature engineering
X_engineered, _ = apply_feature_engineering(X, y)

# Train models
trainer = ModelTrainer()
trainer.prepare_data(X_engineered, y)
trainer.train_all_models()

# Get best model
best_name, best_model = trainer.get_best_model()

# Save model
ModelSerializer.save_model(best_model, 'models/my_model.pkl')
```

### Making Predictions

```python
from src.utils import ModelSerializer

# Load model and preprocessor
model = ModelSerializer.load_model('models/best_model.pkl')
preprocessor = ModelSerializer.load_preprocessing_objects('models/preprocessor.pkl')

# Prepare new data
X_new, _ = preprocessor.fit_transform(df_new, test_mode=False)

# Make predictions
predictions = model.predict(X_new)
```

## 📊 Output Files

The pipeline generates:

### Models
- `models/best_model_[name].pkl` - Best trained model
- `models/preprocessor.pkl` - Preprocessing pipeline

### Visualizations (in `visuals/`)
- Correlation heatmap
- Feature distributions
- Target distribution
- Feature-target relationships
- Missing data visualization
- Prediction vs actual plots
- Residual analysis
- Model comparison charts
- Feature importance plots

### Reports (in `reports/`)
- `analysis_report.txt` - Detailed text report
- `results.json` - Results in JSON format
- `business_insights.txt` - Business recommendations

## 🌐 Optional: Deployment

### Streamlit Dashboard

```bash
streamlit run app/app.py
```

### Flask API

```bash
python app/flask_app.py
```

Access API at `http://localhost:5000`

## 📋 Requirements

- Python 3.8+
- See `requirements.txt` for complete list
- Main libraries: pandas, scikit-learn, xgboost, matplotlib, seaborn

## 🔧 Configuration

### Dataset Parameters
Edit `src/data_generator.py`:
```python
df = generate_housing_dataset(n_samples=1000, random_state=42)
```

### Model Parameters
Edit `src/model_training.py`:
- `test_size` - Train/test split ratio
- `cv` - Number of cross-validation folds
- `random_state` - Reproducibility seed

### Preprocessing Parameters
Edit `src/preprocessing.py`:
- `missing_rate` - Data missing percentage
- Outlier detection threshold
- Scaling method

## 📚 Documentation

Each module includes:
- Detailed docstrings
- Type hints
- Example usage
- Parameter descriptions
- Return value documentation

## 🧪 Testing

Run tests:
```bash
pytest
```

## 🔐 Best Practices Implemented

✅ **Code Quality**
- PEP 8 compliant
- Modular design
- Clear function documentation

✅ **Machine Learning**
- Proper train/test split
- Cross-validation
- Hyperparameter optimization
- No data leakage

✅ **Production Ready**
- Model serialization
- Preprocessing persistence
- Error handling
- Logging support

✅ **Reproducibility**
- Random state control
- Seed management
- Version tracking

## 📈 Performance Expectations

With the included synthetic dataset:
- **Best Model**: Usually Random Forest or XGBoost
- **Expected R² Score**: 0.85-0.95
- **Expected RMSE**: $30,000-$50,000
- **Training Time**: 2-5 minutes

## 🚨 Troubleshooting

### Memory Issues
- Reduce `n_samples` in data generation
- Use subset of features

### Slow Training
- Reduce CV folds in GridSearchCV
- Use RandomizedSearchCV instead

### Missing Dependencies
```bash
pip install --upgrade -r requirements.txt
```

## 📝 Notes

- The project uses synthetic data for demonstration
- For real data, replace `data/housing_data.csv`
- Model performance will vary with different datasets
- Hyperparameters can be tuned for better results

## 🤝 Contributing

Improvements welcome! Areas:
- Additional models
- Custom loss functions
- Advanced feature engineering
- Real-time prediction API
- Dashboard enhancements

## 📄 License

Open source - Use freely for learning and projects

## 👨‍💼 Author

Data Science Team

## 📞 Support

For issues or questions:
1. Check the code comments
2. Review docstrings
3. Examine example usage
4. Check generated reports

## 🎓 Learning Resources

This project demonstrates:
- Machine Learning workflow
- Data preprocessing techniques
- Feature engineering strategies
- Model evaluation best practices
- Production deployment patterns

---

**Happy Predicting! 🚀**
