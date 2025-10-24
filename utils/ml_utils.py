"""
Machine Learning utilities and common functions
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Any, List, Optional
import logging

class MLUtils:
    """
    Common machine learning utilities and preprocessing functions
    """
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.logger = logging.getLogger(__name__)
    
    def preprocess_data(self, df: pd.DataFrame, target_column: str, 
                       test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """
        Standard preprocessing pipeline
        """
        # Separate features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Handle categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            self.encoders[col] = le
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Scale numerical features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.scalers['features'] = scaler
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def evaluate_classification_model(self, model, X_test, y_test, model_name: str = "Model"):
        """
        Comprehensive classification model evaluation
        """
        predictions = model.predict(X_test)
        
        print(f"\n{model_name} Performance:")
        print("-" * 50)
        print(f"Accuracy: {model.score(X_test, y_test):.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, predictions))
        
        # Confusion Matrix
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test, predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'{model_name} - Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.show()
        
        return predictions
    
    def evaluate_regression_model(self, model, X_test, y_test, model_name: str = "Model"):
        """
        Comprehensive regression model evaluation
        """
        predictions = model.predict(X_test)
        
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)
        
        print(f"\n{model_name} Performance:")
        print("-" * 50)
        print(f"Mean Squared Error: {mse:.4f}")
        print(f"Root Mean Squared Error: {rmse:.4f}")
        print(f"R² Score: {r2:.4f}")
        
        # Actual vs Predicted plot
        plt.figure(figsize=(10, 6))
        plt.scatter(y_test, predictions, alpha=0.7)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title(f'{model_name} - Actual vs Predicted')
        plt.show()
        
        return predictions
    
    def plot_feature_importance(self, model, feature_names: List[str], top_n: int = 10):
        """
        Plot feature importance for tree-based models
        """
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False).head(top_n)
            
            plt.figure(figsize=(10, 6))
            sns.barplot(data=importance_df, x='importance', y='feature')
            plt.title('Feature Importance')
            plt.xlabel('Importance')
            plt.tight_layout()
            plt.show()
        else:
            print("Model doesn't have feature_importances_ attribute")

class ProjectTemplate:
    """
    Template for standardized project structure
    """
    
    @staticmethod
    def create_project_structure(project_path: str):
        """Create standard project folder structure"""
        from pathlib import Path
        
        base_path = Path(project_path)
        
        folders = [
            'data/raw',
            'data/processed',
            'notebooks',
            'src',
            'models',
            'reports/figures'
        ]
        
        for folder in folders:
            (base_path / folder).mkdir(parents=True, exist_ok=True)
        
        print(f"Project structure created at {project_path}")

def setup_plotting():
    """Setup consistent plotting style"""
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    # Set default figure size
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 10