"""
Data Generation Module
Generates synthetic dataset for predictive modeling
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os


def generate_housing_dataset(n_samples=1000, random_state=42):
    """
    Generate synthetic housing dataset with realistic features
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    pd.DataFrame
        Generated dataset
    """
    np.random.seed(random_state)
    
    # Generate base features
    data = {
        'age': np.random.randint(1, 100, n_samples),
        'square_feet': np.random.normal(2000, 500, n_samples).astype(int),
        'bedrooms': np.random.randint(1, 6, n_samples),
        'bathrooms': np.random.randint(1, 5, n_samples),
        'garage_spaces': np.random.randint(0, 4, n_samples),
        'pool': np.random.choice([0, 1], n_samples),
        'condition': np.random.choice(['poor', 'fair', 'good', 'excellent'], n_samples),
        'neighborhood_score': np.random.uniform(1, 10, n_samples),
        'lot_size': np.random.normal(10000, 3000, n_samples).astype(int),
        'construction_type': np.random.choice(['wood', 'brick', 'steel', 'concrete'], n_samples),
        'year_built': np.random.randint(1950, 2024, n_samples),
        'stories': np.random.choice([1, 1.5, 2, 2.5, 3], n_samples),
        'parking_type': np.random.choice(['garage', 'carport', 'lot', 'street'], n_samples),
        'proximity_to_highway': np.random.uniform(0, 50, n_samples),  # miles
        'school_rating': np.random.uniform(1, 10, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Ensure positive values
    df['square_feet'] = df['square_feet'].clip(lower=500)
    df['lot_size'] = df['lot_size'].clip(lower=1000)
    df['proximity_to_highway'] = df['proximity_to_highway'].clip(lower=0.1)
    
    # Generate target variable (price) with some correlation to features
    price = (
        100000 +
        df['square_feet'] * 150 +
        df['bedrooms'] * 50000 +
        df['bathrooms'] * 30000 +
        df['garage_spaces'] * 20000 +
        df['pool'] * 40000 +
        (df['neighborhood_score'] ** 2) * 10000 -
        df['age'] * 1000 +
        np.random.normal(0, 50000, n_samples)  # Add noise
    )
    
    df['price'] = price.astype(int).clip(lower=50000)
    
    # Add some missing values randomly (5% missing rate)
    missing_rate = 0.05
    for col in df.columns:
        if df[col].dtype != 'object':
            missing_indices = np.random.choice(df.index, size=int(len(df) * missing_rate), replace=False)
            df.loc[missing_indices, col] = np.nan
    
    # Create price category for classification
    df['price_category'] = pd.cut(df['price'], 
                                   bins=[0, 300000, 500000, 1000000, np.inf],
                                   labels=['budget', 'mid_range', 'premium', 'luxury'])
    
    return df


def save_dataset(df, filepath):
    """
    Save dataset to CSV
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset to save
    filepath : str
        Path to save the file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"Dataset saved to {filepath}")
    print(f"Shape: {df.shape}")
    print(f"\nFirst few rows:\n{df.head()}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nMissing values:\n{df.isnull().sum()}")


if __name__ == "__main__":
    # Generate and save dataset
    df = generate_housing_dataset(n_samples=1000)
    filepath = 'data/housing_data.csv'
    save_dataset(df, filepath)
