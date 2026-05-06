# Setup Instructions

Complete guide to setting up and running the Predictive Modeling Project.

## 📋 Prerequisites

- Python 3.8 or higher
- pip or conda package manager
- Git (optional, for version control)
- 2GB RAM minimum
- 1GB disk space

## 🚀 Quick Start (5 minutes)

### Step 1: Install Dependencies

```bash
# Navigate to project directory
cd PREDECTIVE\ MODELING

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

### Step 2: Run the Complete Pipeline

```bash
# Execute the entire pipeline
python main.py
```

This will:
- Generate synthetic data
- Preprocess and clean data
- Perform EDA
- Engineer features
- Train all models
- Evaluate and compare models
- Save best model
- Generate reports

**Expected runtime: 5-10 minutes**

### Step 3: Access Results

Results are automatically saved to:
- `models/` - Trained models
- `visuals/` - Visualization plots
- `reports/` - Analysis reports
- `data/` - Generated dataset

## 🎯 Detailed Setup

### Option A: Using Python venv (Recommended)

```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate it
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# 3. Upgrade pip
pip install --upgrade pip

# 4. Install requirements
pip install -r requirements.txt

# 5. Verify installation
python -c "import pandas, sklearn, xgboost; print('✓ All packages installed')"
```

### Option B: Using Conda

```bash
# 1. Create conda environment
conda create -n predictive-modeling python=3.10

# 2. Activate it
conda activate predictive-modeling

# 3. Install requirements
pip install -r requirements.txt
```

## 📚 Usage Examples

### Run Complete Pipeline

```bash
python main.py
```

### Run Jupyter Notebook

```bash
# Start Jupyter
jupyter notebook

# Open notebooks/analysis_notebook.ipynb
```

### Launch Streamlit Dashboard

```bash
# Install streamlit if not already installed
pip install streamlit

# Run dashboard
streamlit run app/app.py
```

Access dashboard at `http://localhost:8501`

### Start Flask API

```bash
# Run API
python app/flask_app.py
```

API available at `http://localhost:5000`

### Test API with curl

```bash
# Make a prediction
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

# Check API health
curl http://localhost:5000/health

# Get model info
curl http://localhost:5000/model-info
```

## 🐳 Docker Setup

### Using Docker Compose (Recommended)

```bash
# 1. Install Docker and Docker Compose

# 2. Run services
docker-compose up -d

# 3. Access services
# Flask API: http://localhost:5000
# Streamlit: http://localhost:8501

# 4. View logs
docker-compose logs -f

# 5. Stop services
docker-compose down
```

### Using Docker Only

```bash
# 1. Build image
docker build -t predictive-modeling .

# 2. Run Flask API
docker run -p 5000:5000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  predictive-modeling python app/flask_app.py

# 3. Run Streamlit (in another terminal)
docker run -p 8501:8501 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  predictive-modeling streamlit run app/app.py
```

## 📊 Project Workflow

```
1. Data Generation
   └─> data/housing_data.csv

2. Preprocessing
   └─> Clean, handle missing values, encode, scale

3. EDA
   └─> visuals/*.png

4. Feature Engineering
   └─> Create derived features, select features

5. Model Training
   └─> Train 7 different models
   └─> Hyperparameter tuning
   └─> Cross-validation

6. Evaluation
   └─> Compare models
   └─> Generate reports
   └─> Create visualizations

7. Deployment
   └─> Save models
   └─> Create API
   └─> Build dashboard
```

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Data configuration
DATA_CONFIG = {
    'n_samples': 1000,  # Number of samples
    'test_size': 0.2,   # Train/test split
    'random_state': 42  # Reproducibility
}

# Model configuration
MODEL_CONFIG = {
    'cv_folds': 5,      # Cross-validation folds
    'random_state': 42
}

# Add more configurations as needed
```

## 🔍 Troubleshooting

### Issue: Module not found errors

```bash
# Solution: Ensure src is in path
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

### Issue: Out of memory

```bash
# Solution: Reduce sample size in config.py
DATA_CONFIG['n_samples'] = 500
```

### Issue: Model file not found

```bash
# Solution: Run main.py first to generate models
python main.py
```

### Issue: Port already in use

```bash
# Flask: Change port in flask_app.py
app.run(port=5001)

# Streamlit: Use --server.port flag
streamlit run app/app.py --server.port=8502
```

## 📝 File Structure After Setup

```
PREDECTIVE MODELING/
├── data/
│   └── housing_data.csv
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── evaluation.py
│   └── utils.py
├── models/
│   ├── best_model_*.pkl
│   └── preprocessor.pkl
├── visuals/
│   ├── 01_correlation_heatmap.png
│   ├── 02_target_correlation.png
│   ├── ...
│   └── 11_feature_importance.png
├── notebooks/
│   └── analysis_notebook.ipynb
├── app/
│   ├── app.py (Streamlit)
│   └── flask_app.py
├── reports/
│   ├── analysis_report.txt
│   ├── results.json
│   └── business_insights.txt
├── main.py
├── config.py
├── requirements.txt
├── README.md
├── Dockerfile
├── docker-compose.yml
├── .gitignore
└── SETUP_INSTRUCTIONS.md (this file)
```

## 🧪 Verification

Run these commands to verify setup:

```bash
# Check Python version
python --version  # Should be 3.8+

# Check packages
pip list

# Test imports
python -c "import pandas, sklearn, xgboost; print('✓ All packages installed')"

# Run quick test
python -c "from src.data_generator import generate_housing_dataset; df = generate_housing_dataset(n_samples=10); print(f'✓ Generated {df.shape} dataset')"
```

## 🚦 Next Steps

1. **Read the Documentation**: Review `README.md` for detailed information
2. **Run the Pipeline**: Execute `python main.py`
3. **Explore Results**: Check `visuals/` and `reports/` directories
4. **Launch Dashboard**: Run `streamlit run app/app.py`
5. **Test API**: Use Flask API at `http://localhost:5000`
6. **Study the Code**: Review `src/` modules to understand the pipeline
7. **Customize**: Modify `config.py` for your needs

## 📞 Support

For issues or questions:
1. Check the Troubleshooting section
2. Review the README.md
3. Check inline code comments
4. Review docstrings in source files

## 🎓 Learning Resources

- [Scikit-learn Documentation](https://scikit-learn.org)
- [XGBoost Documentation](https://xgboost.readthedocs.io)
- [Pandas Documentation](https://pandas.pydata.org)
- [Streamlit Documentation](https://docs.streamlit.io)
- [Flask Documentation](https://flask.palletsprojects.com)

## ✅ Checklist

- [ ] Python 3.8+ installed
- [ ] Virtual environment created
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Project structure verified
- [ ] Configuration reviewed
- [ ] Main pipeline executed (`python main.py`)
- [ ] Results verified in `models/`, `visuals/`, `reports/`
- [ ] Jupyter notebook tested
- [ ] Streamlit dashboard launched (optional)
- [ ] Flask API tested (optional)

---

**You're all set! Happy modeling! 🚀**
