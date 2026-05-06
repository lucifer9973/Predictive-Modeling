"""
Exploratory Data Analysis Module
Performs comprehensive EDA and creates visualizations
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import os


class EDAAnalyzer:
    """
    Comprehensive exploratory data analysis
    """
    
    def __init__(self, output_dir='visuals'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
    
    def generate_summary_statistics(self, df):
        """Generate summary statistics"""
        print("\n=== Summary Statistics ===\n")
        
        stats = df.describe().T
        stats['missing_count'] = df.isnull().sum()
        stats['missing_percentage'] = (df.isnull().sum() / len(df)) * 100
        
        print(stats)
        return stats
    
    def generate_correlation_analysis(self, df, target_col='price'):
        """Generate correlation analysis and heatmap"""
        print("\n=== Correlation Analysis ===\n")
        
        # Select only numerical columns
        numerical_df = df.select_dtypes(include=[np.number])
        
        if target_col in numerical_df.columns:
            # Correlation with target
            correlations = numerical_df.corr()[target_col].sort_values(ascending=False)
            print(f"\nCorrelation with {target_col}:")
            print(correlations)
            
            # Create correlation heatmap
            plt.figure(figsize=(12, 10))
            corr_matrix = numerical_df.corr()
            sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                       center=0, square=True, cbar_kws={"shrink": 0.8})
            plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, '01_correlation_heatmap.png'), dpi=300)
            print("✓ Correlation heatmap saved")
            plt.close()
            
            # Target correlation plot
            plt.figure(figsize=(10, 8))
            correlations.drop(target_col).plot(kind='barh')
            plt.xlabel('Correlation Coefficient')
            plt.title(f'Feature Correlation with {target_col}', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, '02_target_correlation.png'), dpi=300)
            print("✓ Target correlation plot saved")
            plt.close()
            
            return correlations
    
    def generate_distribution_plots(self, df, target_col='price', n_features=9):
        """Generate distribution plots for numerical features"""
        print("\n=== Distribution Analysis ===\n")
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target from feature list for this plot
        if target_col in numerical_cols:
            numerical_cols.remove(target_col)
        
        # Plot distributions
        n_cols = 3
        n_rows = (min(n_features, len(numerical_cols)) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten()
        
        for idx, col in enumerate(numerical_cols[:n_features]):
            ax = axes[idx]
            ax.hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
            ax.set_title(f'Distribution of {col}', fontweight='bold')
            ax.set_xlabel(col)
            ax.set_ylabel('Frequency')
        
        # Hide empty subplots
        for idx in range(len(numerical_cols[:n_features]), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '03_feature_distributions.png'), dpi=300)
        print("✓ Distribution plots saved")
        plt.close()
        
        # Target distribution
        if target_col in df.columns:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            axes[0].hist(df[target_col].dropna(), bins=50, edgecolor='black', alpha=0.7, color='skyblue')
            axes[0].set_title(f'Distribution of {target_col}', fontweight='bold')
            axes[0].set_xlabel(target_col)
            axes[0].set_ylabel('Frequency')
            
            axes[1].boxplot(df[target_col].dropna())
            axes[1].set_title(f'Boxplot of {target_col}', fontweight='bold')
            axes[1].set_ylabel(target_col)
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, '04_target_distribution.png'), dpi=300)
            print("✓ Target distribution plot saved")
            plt.close()
    
    def generate_categorical_analysis(self, df):
        """Analyze categorical features"""
        print("\n=== Categorical Analysis ===\n")
        
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        if categorical_cols:
            fig, axes = plt.subplots(1, len(categorical_cols), figsize=(5*len(categorical_cols), 4))
            
            if len(categorical_cols) == 1:
                axes = [axes]
            
            for idx, col in enumerate(categorical_cols):
                value_counts = df[col].value_counts()
                axes[idx].bar(value_counts.index, value_counts.values, edgecolor='black')
                axes[idx].set_title(f'{col} Distribution', fontweight='bold')
                axes[idx].set_xlabel(col)
                axes[idx].set_ylabel('Count')
                axes[idx].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, '05_categorical_distributions.png'), dpi=300)
            print("✓ Categorical distributions saved")
            plt.close()
    
    def generate_feature_target_relationships(self, df, target_col='price', n_features=6):
        """Analyze relationships between features and target"""
        print("\n=== Feature-Target Relationships ===\n")
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if target_col in numerical_cols:
            numerical_cols.remove(target_col)
        
        n_features = min(n_features, len(numerical_cols))
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten()
        
        for idx, col in enumerate(numerical_cols[:n_features]):
            ax = axes[idx]
            ax.scatter(df[col], df[target_col], alpha=0.5, s=30)
            ax.set_title(f'{col} vs {target_col}', fontweight='bold')
            ax.set_xlabel(col)
            ax.set_ylabel(target_col)
            
            # Add trend line
            z = np.polyfit(df[col].dropna(), df[target_col][df[col].notna()], 1)
            p = np.poly1d(z)
            x_line = np.linspace(df[col].min(), df[col].max(), 100)
            ax.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2)
        
        for idx in range(n_features, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '06_feature_target_relationships.png'), dpi=300)
        print("✓ Feature-target relationships saved")
        plt.close()
    
    def generate_missing_data_visualization(self, df):
        """Visualize missing data"""
        print("\n=== Missing Data Analysis ===\n")
        
        missing = df.isnull().sum()
        missing_percent = (missing / len(df)) * 100
        
        missing_df = pd.DataFrame({
            'Missing_Count': missing,
            'Missing_Percentage': missing_percent
        }).sort_values('Missing_Percentage', ascending=False)
        
        missing_df = missing_df[missing_df['Missing_Count'] > 0]
        
        if len(missing_df) > 0:
            print(missing_df)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            missing_df['Missing_Percentage'].plot(kind='barh', ax=ax, color='coral')
            ax.set_xlabel('Missing Percentage (%)')
            ax.set_title('Missing Data by Feature', fontweight='bold')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, '07_missing_data.png'), dpi=300)
            print("✓ Missing data visualization saved")
            plt.close()
        else:
            print("No missing data found!")
    
    def run_full_eda(self, df, target_col='price'):
        """Run complete EDA pipeline"""
        print("\n" + "="*60)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*60)
        
        self.generate_summary_statistics(df)
        self.generate_correlation_analysis(df, target_col)
        self.generate_distribution_plots(df, target_col)
        self.generate_categorical_analysis(df)
        self.generate_feature_target_relationships(df, target_col)
        self.generate_missing_data_visualization(df)
        
        print("\n" + "="*60)
        print(f"✓ All visualizations saved to '{self.output_dir}' directory")
        print("="*60)


if __name__ == "__main__":
    from data_generator import generate_housing_dataset
    
    # Generate dataset and run EDA
    df = generate_housing_dataset(n_samples=1000)
    
    analyzer = EDAAnalyzer(output_dir='visuals')
    analyzer.run_full_eda(df, target_col='price')
