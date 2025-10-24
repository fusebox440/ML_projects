"""
Data loading utilities for the ML Projects Portfolio
"""
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Union, Dict, Any, Optional

class DataLoader:
    """
    Universal data loader for various data formats
    """
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.logger = logging.getLogger(__name__)
    
    def load_csv(self, filepath: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load CSV file with error handling"""
        try:
            df = pd.read_csv(filepath, **kwargs)
            self.logger.info(f"Successfully loaded {filepath} with shape {df.shape}")
            return df
        except Exception as e:
            self.logger.error(f"Error loading {filepath}: {str(e)}")
            raise
    
    def load_data_with_profile(self, filepath: Union[str, Path]) -> Dict[str, Any]:
        """Load data and generate profile information"""
        df = self.load_csv(filepath)
        
        profile = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': dict(df.dtypes),
            'null_counts': dict(df.isnull().sum()),
            'null_percentages': dict((df.isnull().sum() / len(df)) * 100),
            'numeric_columns': list(df.select_dtypes(include=[np.number]).columns),
            'categorical_columns': list(df.select_dtypes(include=['object']).columns)
        }
        
        return df, profile
    
    def save_processed_data(self, df: pd.DataFrame, filepath: Union[str, Path]):
        """Save processed data"""
        df.to_csv(filepath, index=False)
        self.logger.info(f"Saved processed data to {filepath}")

def get_project_data_path(project_category: str, project_name: str) -> Path:
    """Get standardized data path for projects"""
    return Path("src") / project_category / project_name