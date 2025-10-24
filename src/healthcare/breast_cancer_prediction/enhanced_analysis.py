"""
Enhanced Breast Cancer Prediction with Advanced Features
=======================================================

This module provides an enhanced version of the breast cancer prediction model
with additional features, better visualization, and improved model selection.
"""

import sys
sys.path.append('../../../utils')

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from data_loader import DataLoader
from ml_utils import MLUtils
from visualization import VisualizationSuite
import warnings
warnings.filterwarnings('ignore')

class EnhancedBreastCancerPredictor:
    """
    Enhanced breast cancer prediction with multiple models and advanced features
    """
    
    def __init__(self):
        self.data_loader = DataLoader()
        self.ml_utils = MLUtils()
        self.viz_suite = VisualizationSuite()
        self.models = {}
        self.results = {}
        
    def load_and_explore_data(self, data_path: str):
        """Load data and perform comprehensive EDA"""
        print("🔬 ENHANCED BREAST CANCER PREDICTION")
        print("=" * 60)
        
        # Load data with profiling
        self.df, self.data_profile = self.data_loader.load_data_with_profile(data_path)
        
        # Enhanced EDA
        self.viz_suite.exploratory_data_analysis(self.df, 'diagnosis')
        
        return self.df
    
    def feature_engineering(self):
        """Advanced feature engineering"""
        print("\n🔧 ADVANCED FEATURE ENGINEERING")
        print("-" * 40)
        
        # Create feature interaction terms
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        # Ratio features
        if 'radius_mean' in self.df.columns and 'texture_mean' in self.df.columns:
            self.df['radius_texture_ratio'] = self.df['radius_mean'] / (self.df['texture_mean'] + 1e-8)
        
        if 'area_mean' in self.df.columns and 'perimeter_mean' in self.df.columns:
            self.df['area_perimeter_ratio'] = self.df['area_mean'] / (self.df['perimeter_mean'] + 1e-8)
        
        # Statistical features
        mean_cols = [col for col in self.df.columns if 'mean' in col.lower()]
        if len(mean_cols) > 1:
            self.df['mean_features_sum'] = self.df[mean_cols].sum(axis=1)
            self.df['mean_features_std'] = self.df[mean_cols].std(axis=1)
        
        print(f"✅ Created {len([c for c in self.df.columns if c not in numeric_cols])} new features")
        
        return self.df
    
    def prepare_multiple_models(self):
        """Prepare multiple ML models with hyperparameter tuning"""
        print("\n🤖 MULTI-MODEL ENSEMBLE PREPARATION")
        print("-" * 45)
        
        # Model configurations
        self.model_configs = {
            'Random Forest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10]
                }
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                }
            },
            'Logistic Regression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'params': {
                    'C': [0.1, 1, 10, 100],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear']
                }
            },
            'SVM': {
                'model': SVC(random_state=42, probability=True),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear'],
                    'gamma': ['scale', 'auto']
                }
            }
        }
        
        print(f"📋 Prepared {len(self.model_configs)} models for training")
    
    def train_and_evaluate_models(self, target_column='diagnosis'):
        """Train multiple models and compare performance"""
        print("\n🎯 MODEL TRAINING & EVALUATION")
        print("-" * 35)
        
        # Prepare data
        X = self.df.drop(columns=[target_column])
        y = self.df[target_column]
        
        # Encode target if necessary
        if y.dtype == 'object':
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y = le.fit_transform(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train models with cross-validation
        model_scores = {}
        best_models = {}
        
        for name, config in self.model_configs.items():
            print(f"\n🔄 Training {name}...")
            
            # Grid search with cross-validation
            grid_search = GridSearchCV(
                config['model'], 
                config['params'], 
                cv=5, 
                scoring='roc_auc',
                n_jobs=-1
            )
            
            grid_search.fit(X_train_scaled, y_train)
            best_models[name] = grid_search.best_estimator_
            
            # Evaluate model
            y_pred = grid_search.best_estimator_.predict(X_test_scaled)
            y_pred_proba = grid_search.best_estimator_.predict_proba(X_test_scaled)[:, 1]
            
            auc_score = roc_auc_score(y_test, y_pred_proba)
            model_scores[name] = auc_score
            
            print(f"   ✅ {name} AUC Score: {auc_score:.4f}")
            print(f"   🎛️  Best Parameters: {grid_search.best_params_}")
        
        # Store results
        self.results = {
            'model_scores': model_scores,
            'best_models': best_models,
            'test_data': (X_test_scaled, y_test),
            'scaler': scaler
        }
        
        return model_scores, best_models
    
    def create_advanced_visualizations(self):
        """Create comprehensive visualization dashboard"""
        print("\n📊 ADVANCED VISUALIZATION DASHBOARD")
        print("-" * 40)
        
        X_test_scaled, y_test = self.results['test_data']
        
        # ROC Curves for all models
        plt.figure(figsize=(12, 8))
        
        for name, model in self.results['best_models'].items():
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison - Enhanced Breast Cancer Prediction')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # Feature importance for tree-based models
        for name, model in self.results['best_models'].items():
            if hasattr(model, 'feature_importances_'):
                feature_names = [col for col in self.df.columns if col != 'diagnosis']
                self.ml_utils.plot_feature_importance(model, feature_names, top_n=15)
                plt.title(f'{name} - Feature Importance')
                plt.show()
        
        # Performance dashboard
        self.viz_suite.model_performance_dashboard(self.results)
        
        # Project summary
        self.viz_suite.create_project_summary_plot(
            self.results['model_scores'], 
            "Enhanced Breast Cancer Prediction"
        )
    
    def generate_model_insights(self):
        """Generate detailed model insights and recommendations"""
        print("\n💡 MODEL INSIGHTS & RECOMMENDATIONS")
        print("-" * 45)
        
        best_model_name = max(self.results['model_scores'], key=self.results['model_scores'].get)
        best_score = self.results['model_scores'][best_model_name]
        
        print(f"🏆 Best Performing Model: {best_model_name}")
        print(f"🎯 Best AUC Score: {best_score:.4f}")
        
        print(f"\n📈 Model Performance Summary:")
        for name, score in sorted(self.results['model_scores'].items(), key=lambda x: x[1], reverse=True):
            print(f"   {name}: {score:.4f}")
        
        print(f"\n🔍 Data Insights:")
        print(f"   📊 Dataset Size: {self.df.shape[0]} samples, {self.df.shape[1]} features")
        print(f"   🎯 Target Distribution: {dict(self.df['diagnosis'].value_counts())}")
        print(f"   🔢 Missing Values: {self.df.isnull().sum().sum()}")
        
        if hasattr(self.results['best_models'][best_model_name], 'feature_importances_'):
            importances = self.results['best_models'][best_model_name].feature_importances_
            feature_names = [col for col in self.df.columns if col != 'diagnosis']
            top_features = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:5]
            
            print(f"\n🔝 Top 5 Most Important Features:")
            for i, (feature, importance) in enumerate(top_features, 1):
                print(f"   {i}. {feature}: {importance:.4f}")
        
        return {
            'best_model': best_model_name,
            'best_score': best_score,
            'all_scores': self.results['model_scores']
        }

def main():
    """Main execution function"""
    # Initialize enhanced predictor
    predictor = EnhancedBreastCancerPredictor()
    
    # Load and explore data
    data_path = "data.csv"  # Update with actual path
    try:
        df = predictor.load_and_explore_data(data_path)
        
        # Feature engineering
        df_enhanced = predictor.feature_engineering()
        
        # Prepare models
        predictor.prepare_multiple_models()
        
        # Train and evaluate
        scores, models = predictor.train_and_evaluate_models()
        
        # Create visualizations
        predictor.create_advanced_visualizations()
        
        # Generate insights
        insights = predictor.generate_model_insights()
        
        print("\n🎉 Enhanced Analysis Complete!")
        print("Check the generated visualizations and model insights above.")
        
    except FileNotFoundError:
        print("❌ Data file not found. Please update the data_path variable.")
        print("💡 This enhanced script provides a template for advanced analysis.")

if __name__ == "__main__":
    main()