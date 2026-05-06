"""
Feature Engineering Module
Creates derived features and performs feature selection
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.preprocessing import PolynomialFeatures
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    Feature engineering and selection pipeline
    """
    
    def __init__(self):
        self.polynomial_features = None
        self.selected_features = None
        self.feature_importance_scores = {}
    
    def create_derived_features(self, X, y=None):
        """
        Create meaningful derived features
        
        Parameters:
        -----------
        X : pd.DataFrame
            Input features
        y : pd.Series
            Target variable (optional)
        
        Returns:
        --------
        pd.DataFrame
            Dataframe with derived features
        """
        X_new = X.copy()
        
        print("\n=== Creating Derived Features ===\n")
        
        # Feature 1: Interaction between bedrooms and bathrooms
        if 'bedrooms' in X_new.columns and 'bathrooms' in X_new.columns:
            X_new['bedroom_bathroom_ratio'] = X_new['bedrooms'] / (X_new['bathrooms'] + 1)
            print("✓ Created: bedroom_bathroom_ratio")
        
        # Feature 2: Square feet per bedroom
        if 'square_feet' in X_new.columns and 'bedrooms' in X_new.columns:
            X_new['sqft_per_bedroom'] = X_new['square_feet'] / (X_new['bedrooms'] + 1)
            print("✓ Created: sqft_per_bedroom")
        
        # Feature 3: Price per square foot (if target available)
        if 'square_feet' in X_new.columns and y is not None:
            X_new['price_per_sqft'] = y / X_new['square_feet']
            print("✓ Created: price_per_sqft")
        
        # Feature 4: House age groups
        if 'age' in X_new.columns:
            X_new['age_group'] = pd.cut(X_new['age'], bins=[0, 10, 20, 50, 100], 
                                        labels=[0, 1, 2, 3])
            print("✓ Created: age_group")
        
        # Feature 5: Total rooms
        if 'bedrooms' in X_new.columns and 'bathrooms' in X_new.columns:
            X_new['total_rooms'] = X_new['bedrooms'] + X_new['bathrooms']
            print("✓ Created: total_rooms")
        
        # Feature 6: Garage to bedroom ratio
        if 'garage_spaces' in X_new.columns and 'bedrooms' in X_new.columns:
            X_new['garage_bedroom_ratio'] = X_new['garage_spaces'] / (X_new['bedrooms'] + 1)
            print("✓ Created: garage_bedroom_ratio")
        
        # Feature 7: Lot size category
        if 'lot_size' in X_new.columns:
            X_new['lot_size_category'] = pd.qcut(X_new['lot_size'], q=3, 
                                                  labels=[0, 1, 2], duplicates='drop')
            print("✓ Created: lot_size_category")
        
        # Feature 8: Proximity score (inverse of proximity to highway)
        if 'proximity_to_highway' in X_new.columns:
            X_new['proximity_score'] = 1 / (X_new['proximity_to_highway'] + 1)
            print("✓ Created: proximity_score")
        
        # Feature 9: School and neighborhood combined
        if 'school_rating' in X_new.columns and 'neighborhood_score' in X_new.columns:
            X_new['location_quality_score'] = (X_new['school_rating'] + X_new['neighborhood_score']) / 2
            print("✓ Created: location_quality_score")
        
        # Feature 10: Combined amenities score
        if 'pool' in X_new.columns and 'garage_spaces' in X_new.columns:
            X_new['amenities_score'] = X_new['pool'] * 2 + X_new['garage_spaces']
            print("✓ Created: amenities_score")
        
        print(f"\nNew features created: {X_new.shape[1] - X.shape[1]}")
        print(f"Total features: {X_new.shape[1]}")
        
        return X_new
    
    def select_features(self, X, y, k=10, method='kbest'):
        """
        Select k best features based on statistical tests
        
        Parameters:
        -----------
        X : pd.DataFrame
            Input features
        y : pd.Series
            Target variable
        k : int
            Number of features to select
        method : str
            'kbest' or 'mutual_info'
        
        Returns:
        --------
        list
            Selected feature names
        """
        print(f"\n=== Feature Selection (Method: {method}) ===\n")
        
        # Select only numerical features
        X_numeric = X.select_dtypes(include=[np.number])
        
        if method == 'kbest':
            selector = SelectKBest(score_func=f_regression, k=min(k, X_numeric.shape[1]))
        elif method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_regression, k=min(k, X_numeric.shape[1]))
        
        selector.fit(X_numeric, y)
        
        # Get feature scores
        feature_scores = pd.DataFrame({
            'feature': X_numeric.columns,
            'score': selector.scores_
        }).sort_values('score', ascending=False)
        
        self.feature_importance_scores = dict(zip(feature_scores['feature'], feature_scores['score']))
        
        print("Top Features:")
        print(feature_scores)
        
        selected_features = feature_scores.head(k)['feature'].tolist()
        self.selected_features = selected_features
        
        print(f"\nSelected {len(selected_features)} features: {selected_features}")
        
        return selected_features
    
    def handle_multicollinearity(self, X, threshold=0.9):
        """
        Detect and handle multicollinearity using correlation threshold
        
        Parameters:
        -----------
        X : pd.DataFrame
            Input features
        threshold : float
            Correlation threshold (0-1)
        
        Returns:
        --------
        pd.DataFrame
            Features with multicollinearity handled
        """
        print(f"\n=== Handling Multicollinearity (threshold: {threshold}) ===\n")
        
        X_numeric = X.select_dtypes(include=[np.number])
        
        # Calculate correlation matrix
        corr_matrix = X_numeric.corr().abs()
        
        # Find highly correlated feature pairs
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        # Find features to drop
        features_to_drop = []
        for column in upper.columns:
            high_corr_features = upper[upper[column] > threshold].index.tolist()
            if high_corr_features:
                print(f"High correlation found:")
                print(f"  {column} correlated with: {high_corr_features}")
                # Keep the first feature, drop the others
                features_to_drop.extend(high_corr_features[1:])
        
        features_to_drop = list(set(features_to_drop))
        
        if features_to_drop:
            X_reduced = X.drop(columns=features_to_drop)
            print(f"\nDropped {len(features_to_drop)} features due to multicollinearity")
            print(f"Dropped features: {features_to_drop}")
        else:
            X_reduced = X.copy()
            print("No significant multicollinearity detected")
        
        return X_reduced
    
    def get_feature_importance_report(self):
        """Get feature importance report"""
        if self.feature_importance_scores:
            importance_df = pd.DataFrame(list(self.feature_importance_scores.items()),
                                        columns=['Feature', 'Importance Score'])
            return importance_df.sort_values('Importance Score', ascending=False)
        return None


def apply_feature_engineering(X, y=None):
    """
    Complete feature engineering pipeline
    
    Parameters:
    -----------
    X : pd.DataFrame
        Input features
    y : pd.Series
        Target variable (optional)
    
    Returns:
    --------
    pd.DataFrame
        Engineered features
    """
    engineer = FeatureEngineer()
    
    # Create derived features
    X_engineered = engineer.create_derived_features(X, y)
    
    # Handle multicollinearity
    X_engineered = engineer.handle_multicollinearity(X_engineered, threshold=0.95)
    
    # Select top features if target is available
    if y is not None:
        selected_features = engineer.select_features(X_engineered, y, k=15)
        importance_report = engineer.get_feature_importance_report()
        print("\n=== Feature Importance Report ===")
        print(importance_report)
    
    return X_engineered, engineer


if __name__ == "__main__":
    from data_generator import generate_housing_dataset
    from preprocessing import DataPreprocessor
    
    # Generate and preprocess data
    df = generate_housing_dataset(n_samples=1000)
    
    preprocessor = DataPreprocessor()
    X, y = preprocessor.fit_transform(df, target_column='price')
    
    # Apply feature engineering
    X_engineered, engineer = apply_feature_engineering(X, y)
    
    print(f"\n=== Summary ===")
    print(f"Original features: {X.shape[1]}")
    print(f"Engineered features: {X_engineered.shape[1]}")
