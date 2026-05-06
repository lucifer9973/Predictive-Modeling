# Quick Reference Guide

Fast reference for common commands and workflows.

## 🚀 Essential Commands

### Setup
```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run Pipeline
```bash
# Complete pipeline
python main.py

# Generate data only
python -c "from src.data_generator import generate_housing_dataset; df = generate_housing_dataset(); print(df.shape)"

# Run preprocessing only
python -c "from src.preprocessing import DataPreprocessor; pp = DataPreprocessor(); print('Ready')"
```

### Interactive Analysis
```bash
# Start Jupyter
jupyter notebook

# Open analysis_notebook.ipynb in browser
```

## 🌐 Web Applications

### Streamlit Dashboard
```bash
# Launch dashboard
streamlit run app/app.py

# Custom port
streamlit run app/app.py --server.port=8502

# Access: http://localhost:8501
```

### Flask API
```bash
# Start API
python app/flask_app.py

# Access: http://localhost:5000

# Test endpoint
curl http://localhost:5000/health
```

## 🐳 Docker

### Docker Compose (Recommended)
```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down

# Services available:
# - Flask API: http://localhost:5000
# - Streamlit: http://localhost:8501
```

### Docker Only
```bash
# Build image
docker build -t predictive-modeling .

# Run API
docker run -p 5000:5000 predictive-modeling python app/flask_app.py

# Run dashboard
docker run -p 8501:8501 predictive-modeling streamlit run app/app.py
```

## 📊 API Endpoints

### Health Check
```bash
curl http://localhost:5000/health
```

### Model Info
```bash
curl http://localhost:5000/model-info
```

### Single Prediction
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 20,
    "square_feet": 2000,
    "bedrooms": 3,
    "bathrooms": 2,
    "garage_spaces": 2,
    "pool": 0,
    "condition": "good",
    "neighborhood_score": 6.5,
    "lot_size": 10000,
    "construction_type": "brick",
    "year_built": 2000,
    "stories": 2.0,
    "parking_type": "garage",
    "proximity_to_highway": 5.0,
    "school_rating": 7.5
  }'
```

### Batch Predictions
```bash
curl -X POST http://localhost:5000/batch-predict \
  -H "Content-Type: application/json" \
  -d '{
    "records": [
      {record1},
      {record2}
    ]
  }'
```

## 📈 Python API Usage

### Load Model
```python
from src.utils import ModelSerializer

model = ModelSerializer.load_model('models/best_model_xgboost.pkl')
preprocessor = ModelSerializer.load_preprocessing_objects('models/preprocessor.pkl')
```

### Make Prediction
```python
import pandas as pd

input_data = pd.DataFrame({
    'age': [20],
    'square_feet': [2000],
    # ... other features
})

X_processed, _ = preprocessor.fit_transform(input_data, test_mode=False)
prediction = model.predict(X_processed)
print(f"Predicted price: ${prediction[0]:,.0f}")
```

### Train Models
```python
from src.data_generator import generate_housing_dataset
from src.preprocessing import DataPreprocessor
from src.feature_engineering import apply_feature_engineering
from src.model_training import ModelTrainer

# Generate data
df = generate_housing_dataset(n_samples=1000)

# Preprocess
preprocessor = DataPreprocessor()
X, y = preprocessor.fit_transform(df, target_column='price')

# Engineer features
X_engineered, _ = apply_feature_engineering(X, y)

# Train models
trainer = ModelTrainer()
trainer.prepare_data(X_engineered, y)
trainer.train_all_models()
trainer.print_summary()

# Get best model
best_name, best_model = trainer.get_best_model()
```

## 🔧 Configuration

### Modify Data Parameters
Edit `config.py`:
```python
DATA_CONFIG = {
    'n_samples': 500,  # Reduce for faster execution
    'test_size': 0.2,
    'random_state': 42
}
```

### Change Model Parameters
Edit `src/model_training.py`:
```python
trainer = ModelTrainer(random_state=42)
trainer.prepare_data(X, y, test_size=0.2)
```

### Custom Preprocessing
Edit `src/preprocessing.py`:
```python
preprocessor = DataPreprocessor()
X, y = preprocessor.fit_transform(df, target_column='price')
```

## 📊 File Locations

| Purpose | Location |
|---------|----------|
| Generated data | `data/housing_data.csv` |
| Trained models | `models/best_model_*.pkl` |
| Preprocessor | `models/preprocessor.pkl` |
| Visualizations | `visuals/*.png` |
| Reports | `reports/*.txt` |
| Jupyter notebook | `notebooks/analysis_notebook.ipynb` |
| Configuration | `config.py` |

## 🧪 Testing

### Quick Test
```bash
python -c "import src; print('✓ Project setup correct')"
```

### Verify Installation
```bash
python -c "
import pandas as pd
import sklearn
import xgboost
print('✓ All packages installed')
"
```

### Run Notebook
```bash
jupyter nbconvert --to notebook --execute notebooks/analysis_notebook.ipynb
```

## 🐛 Troubleshooting

### Module Not Found
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
python main.py
```

### Out of Memory
```bash
# Edit config.py and reduce n_samples
DATA_CONFIG['n_samples'] = 500
```

### Port Already in Use
```bash
# Linux/Mac: Find process
lsof -i :5000

# Change port
python app/flask_app.py --port 5001
```

### Model Not Loaded
```bash
# Ensure you've run the pipeline
python main.py

# Verify models exist
ls -la models/
```

## 📚 Common Workflows

### Workflow 1: Full Pipeline
```bash
python main.py
streamlit run app/app.py
```

### Workflow 2: Development
```bash
jupyter notebook
# Edit and test in notebook
```

### Workflow 3: API Testing
```bash
python app/flask_app.py
# In another terminal:
curl http://localhost:5000/predict -X POST ...
```

### Workflow 4: Docker Deployment
```bash
docker-compose up -d
# Access services at localhost:5000 and localhost:8501
```

## 📖 Documentation References

- **README.md**: Project overview and features
- **SETUP_INSTRUCTIONS.md**: Detailed setup guide
- **PROJECT_SUMMARY.md**: Completion summary
- **Code docstrings**: Inline documentation
- **config.py**: Configuration reference

## 🎯 Performance Tips

1. **Faster training**: Reduce `n_samples` in config
2. **Less memory**: Reduce `cv_folds` in model training
3. **Parallel processing**: Set `n_jobs=-1` in models
4. **Faster predictions**: Use simpler models (Linear Regression)

## 📞 Quick Help

```bash
# Show project structure
tree -L 2 --gitignore

# Count lines of code
find src -name "*.py" -type f -exec wc -l {} + | tail -1

# List available commands
grep "def " src/*.py | head -20

# Check model size
ls -lh models/
```

## ⚡ Shortcuts

```bash
# View latest results
cat reports/analysis_report.txt

# Open visualizations
open visuals/  # Mac
xdg-open visuals/  # Linux
start visuals/  # Windows

# Edit config quickly
nano config.py  # Or your editor
```

---

**Version**: 1.0.0  
**Last Updated**: May 6, 2026  
**Status**: Active ✅
