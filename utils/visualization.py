"""
Visualization utilities for consistent plotting across projects
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Any
import warnings
warnings.filterwarnings('ignore')

class VisualizationSuite:
    """
    Comprehensive visualization suite for data science projects
    """
    
    def __init__(self, style: str = 'whitegrid', palette: str = 'husl'):
        """Initialize with consistent styling"""
        sns.set_style(style)
        sns.set_palette(palette)
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 11
    
    def exploratory_data_analysis(self, df: pd.DataFrame, target_column: str = None):
        """
        Comprehensive EDA suite
        """
        print("🔍 EXPLORATORY DATA ANALYSIS")
        print("=" * 50)
        
        # Dataset overview
        print(f"📊 Dataset Shape: {df.shape}")
        print(f"📋 Columns: {list(df.columns)}")
        print(f"🔢 Data Types:\n{df.dtypes}")
        print(f"❌ Missing Values:\n{df.isnull().sum()}")
        
        # Statistical summary
        print("\n📈 Statistical Summary:")
        print(df.describe())
        
        # Missing values heatmap
        if df.isnull().sum().sum() > 0:
            plt.figure(figsize=(12, 8))
            sns.heatmap(df.isnull(), cbar=True, yticklabels=False, cmap='viridis')
            plt.title('Missing Values Heatmap')
            plt.show()
        
        # Correlation matrix for numerical columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            plt.figure(figsize=(12, 10))
            correlation_matrix = df[numeric_cols].corr()
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
            plt.title('Correlation Matrix')
            plt.show()
        
        # Distribution plots for numerical columns
        if len(numeric_cols) > 0:
            n_cols = min(3, len(numeric_cols))
            n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
            axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
            
            for i, col in enumerate(numeric_cols):
                if i < len(axes):
                    df[col].hist(bins=30, ax=axes[i], alpha=0.7)
                    axes[i].set_title(f'Distribution of {col}')
                    axes[i].set_xlabel(col)
                    axes[i].set_ylabel('Frequency')
            
            # Hide empty subplots
            for i in range(len(numeric_cols), len(axes)):
                axes[i].hide()
            
            plt.tight_layout()
            plt.show()
        
        # Target variable analysis
        if target_column and target_column in df.columns:
            plt.figure(figsize=(12, 5))
            
            if df[target_column].dtype in ['object', 'bool']:
                plt.subplot(1, 2, 1)
                df[target_column].value_counts().plot(kind='bar')
                plt.title(f'Distribution of {target_column}')
                plt.xticks(rotation=45)
                
                plt.subplot(1, 2, 2)
                df[target_column].value_counts().plot(kind='pie', autopct='%1.1f%%')
                plt.title(f'Proportion of {target_column}')
            else:
                plt.subplot(1, 2, 1)
                df[target_column].hist(bins=30, alpha=0.7)
                plt.title(f'Distribution of {target_column}')
                plt.xlabel(target_column)
                
                plt.subplot(1, 2, 2)
                sns.boxplot(y=df[target_column])
                plt.title(f'Box Plot of {target_column}')
            
            plt.tight_layout()
            plt.show()
    
    def feature_target_relationships(self, df: pd.DataFrame, target_column: str, 
                                   max_features: int = 8):
        """
        Analyze relationships between features and target variable
        """
        features = [col for col in df.columns if col != target_column][:max_features]
        
        n_cols = 2
        n_rows = (len(features) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
        
        for i, feature in enumerate(features):
            if i < len(axes):
                if df[feature].dtype in ['object', 'bool']:
                    sns.boxplot(data=df, x=feature, y=target_column, ax=axes[i])
                    axes[i].tick_params(axis='x', rotation=45)
                else:
                    sns.scatterplot(data=df, x=feature, y=target_column, ax=axes[i], alpha=0.6)
                
                axes[i].set_title(f'{feature} vs {target_column}')
        
        # Hide empty subplots
        for i in range(len(features), len(axes)):
            axes[i].hide()
        
        plt.tight_layout()
        plt.show()
    
    def model_performance_dashboard(self, results: Dict[str, Any]):
        """
        Create a comprehensive model performance dashboard
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Accuracy comparison
        if 'model_scores' in results:
            models = list(results['model_scores'].keys())
            scores = list(results['model_scores'].values())
            
            axes[0, 0].bar(models, scores, color='skyblue', alpha=0.7)
            axes[0, 0].set_title('Model Performance Comparison')
            axes[0, 0].set_ylabel('Score')
            axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Feature importance (if available)
        if 'feature_importance' in results:
            feature_imp = results['feature_importance']
            axes[0, 1].barh(feature_imp['feature'], feature_imp['importance'])
            axes[0, 1].set_title('Feature Importance')
            axes[0, 1].set_xlabel('Importance')
        
        # Prediction vs Actual (for regression)
        if 'predictions' in results and 'actual' in results:
            axes[1, 0].scatter(results['actual'], results['predictions'], alpha=0.6)
            axes[1, 0].plot([results['actual'].min(), results['actual'].max()], 
                          [results['actual'].min(), results['actual'].max()], 'r--', lw=2)
            axes[1, 0].set_xlabel('Actual Values')
            axes[1, 0].set_ylabel('Predicted Values')
            axes[1, 0].set_title('Actual vs Predicted')
        
        # Learning curve (if available)
        if 'learning_curve' in results:
            train_scores = results['learning_curve']['train_scores']
            val_scores = results['learning_curve']['val_scores']
            train_sizes = results['learning_curve']['train_sizes']
            
            axes[1, 1].plot(train_sizes, train_scores, 'o-', label='Training Score')
            axes[1, 1].plot(train_sizes, val_scores, 'o-', label='Validation Score')
            axes[1, 1].set_xlabel('Training Set Size')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].set_title('Learning Curve')
            axes[1, 1].legend()
        
        plt.tight_layout()
        plt.show()
    
    def create_project_summary_plot(self, project_metrics: Dict[str, float], 
                                  project_name: str):
        """
        Create a summary visualization for project results
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Metrics bar chart
        metrics = list(project_metrics.keys())
        values = list(project_metrics.values())
        
        bars = ax1.bar(metrics, values, color='lightcoral', alpha=0.7)
        ax1.set_title(f'{project_name} - Performance Metrics')
        ax1.set_ylabel('Score')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom')
        
        # Radar chart for multiple metrics
        if len(metrics) >= 3:
            angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
            values_radar = values + [values[0]]  # Complete the circle
            angles_radar = np.concatenate((angles, [angles[0]]))
            
            ax2 = plt.subplot(122, projection='polar')
            ax2.plot(angles_radar, values_radar, 'o-', linewidth=2, color='darkblue')
            ax2.fill(angles_radar, values_radar, alpha=0.25, color='lightblue')
            ax2.set_xticks(angles)
            ax2.set_xticklabels(metrics)
            ax2.set_title(f'{project_name} - Metrics Radar')
        
        plt.tight_layout()
        plt.show()

def quick_plot(df: pd.DataFrame, x: str, y: str = None, kind: str = 'scatter'):
    """Quick plotting function for rapid visualization"""
    plt.figure(figsize=(10, 6))
    
    if kind == 'scatter' and y:
        sns.scatterplot(data=df, x=x, y=y)
    elif kind == 'hist':
        df[x].hist(bins=30, alpha=0.7)
    elif kind == 'box' and y:
        sns.boxplot(data=df, x=x, y=y)
    elif kind == 'bar':
        df[x].value_counts().plot(kind='bar')
    
    plt.title(f'{kind.title()} Plot: {x}' + (f' vs {y}' if y else ''))
    plt.show()