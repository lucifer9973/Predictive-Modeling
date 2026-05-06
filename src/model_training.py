"""
Model Training Module
Builds and trains multiple machine learning models
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    Train and evaluate multiple ML models
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
    
    def prepare_data(self, X, y, test_size=0.2, random_state=42):
        """
        Split data into train and test sets
        
        Parameters:
        -----------
        X : pd.DataFrame
            Features
        y : pd.Series
            Target
        test_size : float
            Test set fraction
        random_state : int
            Random seed
        """
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"\n=== Data Split ===")
        print(f"Training set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}")
    
    def train_linear_regression(self):
        """Train Linear Regression model"""
        print("\n--- Training Linear Regression ---")
        
        model = LinearRegression()
        model.fit(self.X_train, self.y_train)
        
        self.models['Linear Regression'] = model
        self._evaluate_model('Linear Regression', model)
    
    def train_ridge_regression(self):
        """Train Ridge Regression with hyperparameter tuning"""
        print("\n--- Training Ridge Regression ---")
        
        param_grid = {'alpha': [0.1, 1, 10, 100]}
        ridge = Ridge()
        
        grid_search = GridSearchCV(ridge, param_grid, cv=5, scoring='r2')
        grid_search.fit(self.X_train, self.y_train)
        
        best_model = grid_search.best_estimator_
        self.models['Ridge Regression'] = best_model
        
        print(f"Best alpha: {grid_search.best_params_['alpha']}")
        self._evaluate_model('Ridge Regression', best_model)
    
    def train_lasso_regression(self):
        """Train Lasso Regression with hyperparameter tuning"""
        print("\n--- Training Lasso Regression ---")
        
        param_grid = {'alpha': [0.001, 0.01, 0.1, 1]}
        lasso = Lasso()
        
        grid_search = GridSearchCV(lasso, param_grid, cv=5, scoring='r2')
        grid_search.fit(self.X_train, self.y_train)
        
        best_model = grid_search.best_estimator_
        self.models['Lasso Regression'] = best_model
        
        print(f"Best alpha: {grid_search.best_params_['alpha']}")
        self._evaluate_model('Lasso Regression', best_model)
    
    def train_decision_tree(self):
        """Train Decision Tree with hyperparameter tuning"""
        print("\n--- Training Decision Tree ---")
        
        param_grid = {
            'max_depth': [5, 10, 15, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        dt = DecisionTreeRegressor(random_state=self.random_state)
        grid_search = GridSearchCV(dt, param_grid, cv=5, scoring='r2', n_jobs=-1)
        grid_search.fit(self.X_train, self.y_train)
        
        best_model = grid_search.best_estimator_
        self.models['Decision Tree'] = best_model
        
        print(f"Best parameters: {grid_search.best_params_}")
        self._evaluate_model('Decision Tree', best_model)
    
    def train_random_forest(self):
        """Train Random Forest with hyperparameter tuning"""
        print("\n--- Training Random Forest ---")
        
        param_dist = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'max_features': ['sqrt', 'log2']
        }
        
        rf = RandomForestRegressor(random_state=self.random_state, n_jobs=-1)
        random_search = RandomizedSearchCV(rf, param_dist, n_iter=10, cv=5, 
                                          scoring='r2', random_state=self.random_state, n_jobs=-1)
        random_search.fit(self.X_train, self.y_train)
        
        best_model = random_search.best_estimator_
        self.models['Random Forest'] = best_model
        
        print(f"Best parameters: {random_search.best_params_}")
        self._evaluate_model('Random Forest', best_model)
    
    def train_gradient_boosting(self):
        """Train Gradient Boosting with hyperparameter tuning"""
        print("\n--- Training Gradient Boosting ---")
        
        param_dist = {
            'n_estimators': [100, 200],
            'learning_rate': [0.01, 0.1],
            'max_depth': [3, 5, 7],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        }
        
        gb = GradientBoostingRegressor(random_state=self.random_state)
        random_search = RandomizedSearchCV(gb, param_dist, n_iter=8, cv=5,
                                          scoring='r2', random_state=self.random_state)
        random_search.fit(self.X_train, self.y_train)
        
        best_model = random_search.best_estimator_
        self.models['Gradient Boosting'] = best_model
        
        print(f"Best parameters: {random_search.best_params_}")
        self._evaluate_model('Gradient Boosting', best_model)
    
    def train_xgboost(self):
        """Train XGBoost with hyperparameter tuning"""
        print("\n--- Training XGBoost ---")
        
        param_dist = {
            'n_estimators': [100, 200],
            'learning_rate': [0.01, 0.1],
            'max_depth': [3, 5, 7],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
            'gamma': [0, 1]
        }
        
        xgb_model = xgb.XGBRegressor(random_state=self.random_state, n_jobs=-1)
        random_search = RandomizedSearchCV(xgb_model, param_dist, n_iter=8, cv=5,
                                          scoring='r2', random_state=self.random_state, n_jobs=-1)
        random_search.fit(self.X_train, self.y_train)
        
        best_model = random_search.best_estimator_
        self.models['XGBoost'] = best_model
        
        print(f"Best parameters: {random_search.best_params_}")
        self._evaluate_model('XGBoost', best_model)
    
    def _evaluate_model(self, name, model):
        """Evaluate model on test set"""
        y_pred_train = model.predict(self.X_train)
        y_pred_test = model.predict(self.X_test)
        
        # Calculate metrics
        train_rmse = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
        train_mae = mean_absolute_error(self.y_train, y_pred_train)
        test_mae = mean_absolute_error(self.y_test, y_pred_test)
        train_r2 = r2_score(self.y_train, y_pred_train)
        test_r2 = r2_score(self.y_test, y_pred_test)
        
        # Cross-validation
        cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5, scoring='r2')
        
        self.results[name] = {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions': y_pred_test
        }
        
        print(f"Train RMSE: {train_rmse:.2f} | Test RMSE: {test_rmse:.2f}")
        print(f"Train R²: {train_r2:.4f} | Test R²: {test_r2:.4f}")
        print(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    def train_all_models(self):
        """Train all models"""
        print("\n" + "="*60)
        print("TRAINING ALL MODELS")
        print("="*60)
        
        self.train_linear_regression()
        self.train_ridge_regression()
        self.train_lasso_regression()
        self.train_decision_tree()
        self.train_random_forest()
        self.train_gradient_boosting()
        self.train_xgboost()
    
    def get_results_dataframe(self):
        """Get results as dataframe"""
        results_df = pd.DataFrame(self.results).T
        results_df = results_df[['train_rmse', 'test_rmse', 'train_mae', 'test_mae',
                                  'train_r2', 'test_r2', 'cv_mean', 'cv_std']]
        return results_df.sort_values('test_r2', ascending=False)
    
    def get_best_model(self):
        """Get best model based on test R² score"""
        best_model_name = self.get_results_dataframe().index[0]
        self.best_model = self.models[best_model_name]
        print(f"\nBest Model: {best_model_name}")
        return best_model_name, self.best_model
    
    def print_summary(self):
        """Print model comparison summary"""
        print("\n" + "="*60)
        print("MODEL COMPARISON SUMMARY")
        print("="*60)
        print(self.get_results_dataframe().to_string())
        print("="*60)


if __name__ == "__main__":
    from data_generator import generate_housing_dataset
    from preprocessing import DataPreprocessor
    from feature_engineering import apply_feature_engineering
    
    # Generate and preprocess data
    df = generate_housing_dataset(n_samples=1000)
    
    preprocessor = DataPreprocessor()
    X, y = preprocessor.fit_transform(df, target_column='price')
    
    # Feature engineering
    X_engineered, _ = apply_feature_engineering(X, y)
    
    # Train models
    trainer = ModelTrainer()
    trainer.prepare_data(X_engineered, y)
    trainer.train_all_models()
    trainer.print_summary()
    
    best_name, best_model = trainer.get_best_model()
