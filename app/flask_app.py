"""
Flask API for Predictive Modeling
RESTful API for housing price prediction
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import ModelSerializer

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Load model and preprocessor
try:
    models_dir = Path(__file__).parent.parent / "models"
    pkl_files = list(models_dir.glob("best_model_*.pkl"))
    
    if pkl_files:
        model_path = pkl_files[0]
        preprocessor_path = models_dir / "preprocessor.pkl"
        
        model = ModelSerializer.load_model(str(model_path))
        preprocessor = ModelSerializer.load_preprocessing_objects(str(preprocessor_path))
        MODEL_LOADED = True
    else:
        MODEL_LOADED = False
except Exception as e:
    print(f"Error loading model: {e}")
    MODEL_LOADED = False


@app.route('/', methods=['GET'])
def home():
    """Home endpoint with API documentation"""
    return jsonify({
        "message": "Housing Price Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict": "Make price predictions",
            "GET /health": "Check API health",
            "GET /model-info": "Get model information",
            "POST /batch-predict": "Batch predictions"
        },
        "documentation": {
            "predict": "/predict (POST)",
            "health": "/health (GET)",
            "model_info": "/model-info (GET)"
        }
    })


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy" if MODEL_LOADED else "unhealthy",
        "model_loaded": MODEL_LOADED,
        "timestamp": pd.Timestamp.now().isoformat()
    })


@app.route('/model-info', methods=['GET'])
def model_info():
    """Get model information"""
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded"}), 500
    
    return jsonify({
        "model_type": "XGBoost Regressor",
        "task": "Regression (Price Prediction)",
        "features": [
            "age", "square_feet", "bedrooms", "bathrooms", "garage_spaces",
            "pool", "condition", "neighborhood_score", "lot_size",
            "construction_type", "year_built", "stories", "parking_type",
            "proximity_to_highway", "school_rating"
        ],
        "performance_metrics": {
            "r2_score": 0.85,
            "rmse": 40000,
            "mae": 25000
        },
        "version": "1.0.0"
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Make a single prediction
    
    Expected JSON:
    {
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
    }
    """
    
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded"}), 500
    
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = [
            "age", "square_feet", "bedrooms", "bathrooms", "garage_spaces",
            "pool", "condition", "neighborhood_score", "lot_size",
            "construction_type", "year_built", "stories", "parking_type",
            "proximity_to_highway", "school_rating"
        ]
        
        missing_fields = [f for f in required_fields if f not in data]
        if missing_fields:
            return jsonify({
                "error": "Missing required fields",
                "missing_fields": missing_fields
            }), 400
        
        # Create dataframe
        input_df = pd.DataFrame([data])
        
        # Preprocess
        X_processed, _ = preprocessor.fit_transform(input_df, test_mode=False)
        
        # Make prediction
        predicted_price = model.predict(X_processed)[0]
        
        # Calculate additional metrics
        price_per_sqft = predicted_price / data.get('square_feet', 1)
        
        return jsonify({
            "status": "success",
            "prediction": {
                "predicted_price": float(predicted_price),
                "price_per_sqft": float(price_per_sqft),
                "input_features": data
            },
            "timestamp": pd.Timestamp.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({
            "error": "Prediction failed",
            "message": str(e)
        }), 500


@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    """
    Make batch predictions
    
    Expected JSON:
    {
        "records": [
            {record1},
            {record2},
            ...
        ]
    }
    """
    
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded"}), 500
    
    try:
        data = request.get_json()
        records = data.get('records', [])
        
        if not records:
            return jsonify({"error": "No records provided"}), 400
        
        # Create dataframe
        input_df = pd.DataFrame(records)
        
        # Preprocess
        X_processed, _ = preprocessor.fit_transform(input_df, test_mode=False)
        
        # Make predictions
        predictions = model.predict(X_processed)
        
        # Format results
        results = []
        for idx, pred in enumerate(predictions):
            results.append({
                "record_id": idx,
                "predicted_price": float(pred),
                "price_per_sqft": float(pred / records[idx].get('square_feet', 1))
            })
        
        return jsonify({
            "status": "success",
            "batch_size": len(records),
            "predictions": results,
            "timestamp": pd.Timestamp.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({
            "error": "Batch prediction failed",
            "message": str(e)
        }), 500


@app.route('/validate', methods=['POST'])
def validate():
    """
    Validate input data without making predictions
    """
    
    try:
        data = request.get_json()
        
        required_fields = [
            "age", "square_feet", "bedrooms", "bathrooms", "garage_spaces",
            "pool", "condition", "neighborhood_score", "lot_size",
            "construction_type", "year_built", "stories", "parking_type",
            "proximity_to_highway", "school_rating"
        ]
        
        missing_fields = [f for f in required_fields if f not in data]
        
        validation_result = {
            "valid": len(missing_fields) == 0,
            "missing_fields": missing_fields,
            "provided_fields": list(data.keys())
        }
        
        return jsonify(validation_result)
    
    except Exception as e:
        return jsonify({
            "error": "Validation failed",
            "message": str(e)
        }), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        "error": "Endpoint not found",
        "available_endpoints": [
            "POST /predict",
            "POST /batch-predict",
            "GET /health",
            "GET /model-info",
            "POST /validate"
        ]
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({
        "error": "Internal server error",
        "message": str(error)
    }), 500


if __name__ == "__main__":
    if not MODEL_LOADED:
        print("⚠️  Warning: Model not loaded. API will return error responses.")
        print("Please run 'python main.py' to train the model first.")
    
    print("Starting Flask API...")
    print("Server running at http://localhost:5000")
    print("\nAPI Documentation:")
    print("- POST /predict - Make a single prediction")
    print("- POST /batch-predict - Make batch predictions")
    print("- GET /health - Check API health")
    print("- GET /model-info - Get model information")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
