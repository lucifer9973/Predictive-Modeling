"""
Data Preprocessing Module
Handles data cleaning, transformation, and preparation
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    Comprehensive data preprocessing pipeline
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputers = {}
        self.encoders = {}
        self.numerical_features = []
        self.categorical_features = []
        self.feature_columns = []
        
    def fit_transform(self, df, target_column='price', test_mode=False):
        """
        Fit preprocessor and transform data
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        target_column : str
            Name of target column
        test_mode : bool
            If True, performs fit_transform. If False, only transforms.
        
        Returns:
        --------
        pd.DataFrame
            Processed dataframe
        pd.Series
            Target variable
        """
        df_processed = df.copy()
        
        # Separate target
        if target_column in df_processed.columns:
            y = df_processed[target_column].copy()
            X = df_processed.drop(columns=[target_column, 'price_category'], errors='ignore')
        else:
            X = df_processed.copy()
            y = None
        
        # Step 1: Handle duplicates
        initial_shape = X.shape[0]
        X = X.drop_duplicates()
        print(f"Duplicates removed: {initial_shape - X.shape[0]} rows")
        
        # Step 2: Identify feature types
        self.numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_features = X.select_dtypes(include=['object']).columns.tolist()
        self.feature_columns = self.numerical_features + self.categorical_features
        
        # Step 3: Handle missing values
        X = self._handle_missing_values(X, test_mode)
        
        # Step 4: Handle outliers
        X = self._handle_outliers(X)
        
        # Step 5: Encode categorical variables
        X = self._encode_categorical(X, test_mode)
        
        # Step 6: Scale numerical features
        X = self._scale_features(X, test_mode)
        
        print(f"\nPreprocessing complete!")
        print(f"Final shape: {X.shape}")
        print(f"Features: {X.columns.tolist()}")
        
        return X, y
    
    def _handle_missing_values(self, X, test_mode=False):
        """Handle missing values using imputation"""
        print("\n--- Handling Missing Values ---")
        
        missing_summary = X.isnull().sum()
        if missing_summary.sum() > 0:
            print(f"Missing values found:\n{missing_summary[missing_summary > 0]}")
            
            # Impute numerical features with median
            for col in self.numerical_features:
                if col in X.columns and X[col].isnull().sum() > 0:
                    if test_mode:
                        imputer = SimpleImputer(strategy='median')
                        X[col] = imputer.fit_transform(X[[col]])
                        self.imputers[col] = imputer
                    else:
                        if col in self.imputers:
                            X[col] = self.imputers[col].transform(X[[col]])
            
            # Impute categorical features with mode
            for col in self.categorical_features:
                if col in X.columns and X[col].isnull().sum() > 0:
                    X[col].fillna(X[col].mode()[0], inplace=True)
        
        return X
    
    def _handle_outliers(self, X):
        """Detect and handle outliers using IQR method"""
        print("\n--- Handling Outliers ---")
        
        outlier_cols = []
        for col in self.numerical_features:
            if col in X.columns:
                Q1 = X[col].quantile(0.25)
                Q3 = X[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = ((X[col] < lower_bound) | (X[col] > upper_bound)).sum()
                if outliers > 0:
                    # Cap outliers instead of removing
                    X[col] = X[col].clip(lower=lower_bound, upper=upper_bound)
                    outlier_cols.append(f"{col}: {outliers} outliers capped")
        
        if outlier_cols:
            print("Outliers handled:\n" + "\n".join(outlier_cols))
        else:
            print("No significant outliers detected")
        
        return X
    
    def _encode_categorical(self, X, test_mode=False):
        """Encode categorical variables"""
        print("\n--- Encoding Categorical Variables ---")
        
        for col in self.categorical_features:
            if col in X.columns:
                if test_mode:
                    encoder = LabelEncoder()
                    X[col] = encoder.fit_transform(X[col].astype(str))
                    self.encoders[col] = encoder
                else:
                    if col in self.encoders:
                        X[col] = self.encoders[col].transform(X[col].astype(str))
        
        print(f"Encoded {len(self.categorical_features)} categorical features")
        return X
    
    def _scale_features(self, X, test_mode=False):
        """Scale numerical features"""
        print("\n--- Scaling Numerical Features ---")
        
        if test_mode:
            X_scaled = self.scaler.fit_transform(X[self.numerical_features])
        else:
            X_scaled = self.scaler.transform(X[self.numerical_features])
        
        X[self.numerical_features] = X_scaled
        print(f"Scaled {len(self.numerical_features)} numerical features")
        
        return X
    
    def get_feature_info(self):
        """Return information about processed features"""
        return {
            'numerical_features': self.numerical_features,
            'categorical_features': self.categorical_features,
            'total_features': len(self.feature_columns),
            'feature_columns': self.feature_columns
        }


def create_preprocessing_report(X_original, X_processed, y):
    """Create a preprocessing report"""
    report = {
        'Original Shape': X_original.shape,
        'Processed Shape': X_processed.shape,
        'Target Variable': {
            'Type': str(y.dtype),
            'Mean': float(y.mean()),
            'Std': float(y.std()),
            'Min': float(y.min()),
            'Max': float(y.max())
        },
        'Feature Statistics': {
            'Numerical Count': len(X_processed.select_dtypes(include=[np.number]).columns),
            'Categorical Count': len(X_processed.select_dtypes(include=['object']).columns)
        }
    }
    return report


if __name__ == "__main__":
    from data_generator import generate_housing_dataset
    
    # Generate and preprocess data
    df = generate_housing_dataset(n_samples=1000)
    
    preprocessor = DataPreprocessor()
    X, y = preprocessor.fit_transform(df, target_column='price')
    
    print("\n=== Preprocessing Report ===")
    report = create_preprocessing_report(df.drop(columns=['price', 'price_category']), X, y)
    for key, value in report.items():
        print(f"\n{key}:")
        if isinstance(value, dict):
            for k, v in value.items():
                print(f"  {k}: {v}")
        else:
            print(f"  {value}")
