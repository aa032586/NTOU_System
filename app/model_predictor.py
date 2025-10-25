"""
XGBoost Model Predictor for Processing Time Prediction

This module handles model loading, feature preparation, and predictions
for the microservice processing time prediction system.
"""

import os
import json
import logging
import time
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import xgboost as xgb
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelPredictor:
    """
    Handles XGBoost model loading and predictions
    """
    
    def __init__(self, model_path: str = "/run/model/best_model.xgboost", 
                 metadata_path: str = "/run/model/model_metadata.json"):
        """
        Initialize the model predictor
        
        Args:
            model_path: Path to the XGBoost model file
            metadata_path: Path to the model metadata JSON file
        """
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.model: Optional[xgb.Booster] = None
        self.metadata: Dict[str, Any] = {}
        self.feature_names: List[str] = []
        self.is_loaded = False
        
        # Try to load model on initialization
        self.load_model()
    
    def load_model(self) -> bool:
        """
        Load the XGBoost model and metadata
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Check if model file exists
            if not os.path.exists(self.model_path):
                logger.warning(f"Model file not found at {self.model_path}")
                return False
            
            # Load the XGBoost model
            self.model = xgb.Booster()
            self.model.load_model(self.model_path)
            logger.info(f"Successfully loaded XGBoost model from {self.model_path}")
            
            # Load metadata if available
            if os.path.exists(self.metadata_path):
                with open(self.metadata_path, 'r') as f:
                    self.metadata = json.load(f)
                logger.info(f"Loaded model metadata: {self.metadata.get('training_info', {})}")
            
            # Get expected feature count from metadata or model
            expected_features = self.metadata.get('training_info', {}).get('feature_count', 77)
            
            # Generate feature names (matching the order from feature_engineering.py)
            self.feature_names = self._generate_feature_names()
            
            self.is_loaded = True
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            self.is_loaded = False
            return False
    
    def _generate_feature_names(self) -> List[str]:
        """
        Generate the list of feature names in the correct order
        This must match exactly with FeatureEngineering.get_default_feature_order()
        Note: window_start is NOT included in the model features
        """
        # Base features (14 - without window_start which is metadata)
        base_features = [
            'processing_time_open', 'processing_time_close', 
            'processing_time_high', 'processing_time_low',
            'processing_time_mean', 'processing_time_median', 
            'processing_time_std', 'processing_time_p95', 'processing_time_p99',
            'volume', 'avg_pods_total',
            'success_rate', 'client_error_rate', 'server_error_rate'
        ]
        
        # Rolling features for lag and MA calculations
        # MUST match exactly prepare_unified_dataset.py lines 65-73
        rolling_features = [
            'volume',
            'processing_time_mean',
            'processing_time_median',
            'processing_time_std',
            'processing_time_p95',
            'processing_time_p99',
            'success_rate'
        ]
        
        # Lag features (21) - 7 features × 3 windows
        lag_features = []
        for lag in [1, 5, 10]:
            for feature in rolling_features:
                lag_features.append(f'{feature}_lag_{lag}')
        
        # MA and EMA features (42) - 7 features × 3 periods × 2 types
        ma_features = []
        for period in [5, 15, 30]:
            for feature in rolling_features:
                ma_features.append(f'{feature}_ma_{period}')
                ma_features.append(f'{feature}_ema_{period}')
        
        # Total: 14 + 21 + 42 = 77 features
        return base_features + lag_features + ma_features
    
    def predict(self, features: Dict[str, Any], 
                include_confidence: bool = True) -> Dict[str, Any]:
        """
        Make a prediction using the loaded model
        
        Args:
            features: Dictionary of features from FeatureEngineering
            include_confidence: Whether to include confidence metrics
            
        Returns:
            Dictionary containing prediction and metadata
        """
        if not self.is_loaded:
            # Try to load model again
            if not self.load_model():
                return {
                    'error': 'Model not loaded',
                    'fallback_prediction': features.get('processing_time_mean', 60.0)
                }
        
        try:
            # Convert features dict to numpy array in correct order
            feature_vector = self._prepare_feature_vector(features)
            
            # Create DMatrix for XGBoost with feature names
            dmatrix = xgb.DMatrix(feature_vector.reshape(1, -1), feature_names=self.feature_names)
            
            # Make prediction
            prediction = self.model.predict(dmatrix)[0]
            
            # Build response
            result = {
                'prediction': float(prediction),
                'unit': 'milliseconds',
                'target': 'processing_time_mean_next_minute',
                'timestamp': int(time.time() * 1000),
                'model_version': self.metadata.get('training_info', {}).get('timestamp', 'unknown')
            }
            
            # Add confidence metrics if requested
            if include_confidence:
                result['confidence'] = self._calculate_confidence(features, prediction)
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            return {
                'error': str(e),
                'fallback_prediction': features.get('processing_time_mean', 60.0)
            }
    
    def _prepare_feature_vector(self, features: Dict[str, Any]) -> np.ndarray:
        """
        Convert feature dictionary to numpy array in correct order
        
        Args:
            features: Feature dictionary from FeatureEngineering
            
        Returns:
            Numpy array of features in correct order
        """
        vector = []
        for name in self.feature_names:
            # Use 0 as default for missing features
            vector.append(features.get(name, 0))
        
        return np.array(vector, dtype=np.float32)
    
    def _calculate_confidence(self, features: Dict[str, Any], 
                             prediction: float) -> Dict[str, Any]:
        """
        Calculate confidence metrics for the prediction
        
        Args:
            features: Input features used for prediction
            prediction: The predicted value
            
        Returns:
            Dictionary with confidence metrics
        """
        # Base confidence on data quality if available
        confidence_score = 0.5  # Default medium confidence
        
        # Check for bootstrap features (cold start)
        if 'data_quality' in features:
            quality = features.get('data_quality', {})
            confidence_score = quality.get('quality_score', 0.5)
        
        # Additional heuristics based on prediction range
        # Based on dataset_summary.json statistics
        service_ranges = {
            '1000': {'min': 10, 'max': 100, 'typical': 42.9},  # Auth
            '0100': {'min': 20, 'max': 150, 'typical': 72.1},  # User
            '0010': {'min': 20, 'max': 180, 'typical': 79.7},  # Post
            '0001': {'min': 20, 'max': 180, 'typical': 79.7},  # Comment
        }
        
        # Get service-specific range
        service_id = features.get('service_id', '1111')
        ranges = service_ranges.get(service_id, {'min': 10, 'max': 200, 'typical': 60})
        
        # Check if prediction is within reasonable bounds
        if ranges['min'] <= prediction <= ranges['max']:
            range_confidence = 0.9
        elif ranges['min'] * 0.5 <= prediction <= ranges['max'] * 1.5:
            range_confidence = 0.7
        else:
            range_confidence = 0.3
        
        # Combine confidence factors
        final_confidence = (confidence_score * 0.7 + range_confidence * 0.3)
        
        return {
            'score': round(final_confidence, 2),
            'level': self._get_confidence_level(final_confidence),
            'factors': {
                'data_quality': round(confidence_score, 2),
                'prediction_range': round(range_confidence, 2)
            }
        }
    
    def _get_confidence_level(self, score: float) -> str:
        """Map confidence score to level"""
        if score >= 0.9:
            return 'very_high'
        elif score >= 0.75:
            return 'high'
        elif score >= 0.5:
            return 'medium'
        elif score >= 0.25:
            return 'low'
        else:
            return 'very_low'
    
    def batch_predict(self, feature_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Make predictions for multiple feature sets
        
        Args:
            feature_list: List of feature dictionaries
            
        Returns:
            List of prediction results
        """
        if not self.is_loaded:
            if not self.load_model():
                return [{'error': 'Model not loaded'} for _ in feature_list]
        
        try:
            # Prepare all feature vectors
            vectors = []
            for features in feature_list:
                vectors.append(self._prepare_feature_vector(features))
            
            # Stack into matrix
            feature_matrix = np.vstack(vectors)
            
            # Create DMatrix with feature names
            dmatrix = xgb.DMatrix(feature_matrix, feature_names=self.feature_names)
            
            # Make batch predictions
            predictions = self.model.predict(dmatrix)
            
            # Build results
            results = []
            for i, (features, pred) in enumerate(zip(feature_list, predictions)):
                result = {
                    'index': i,
                    'prediction': float(pred),
                    'unit': 'milliseconds',
                    'confidence': self._calculate_confidence(features, pred)
                }
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {str(e)}")
            return [{'error': str(e)} for _ in feature_list]
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model
        
        Returns:
            Dictionary with model information
        """
        if not self.is_loaded:
            return {
                'status': 'not_loaded',
                'model_path': self.model_path,
                'exists': os.path.exists(self.model_path)
            }
        
        info = {
            'status': 'loaded',
            'model_path': self.model_path,
            'feature_count': len(self.feature_names),
            'metadata': self.metadata,
            'model_stats': {
                'num_trees': self.model.num_boosted_rounds() if self.model else 0,
            }
        }
        
        # Add performance metrics if available
        if 'performance_metrics' in self.metadata:
            info['performance'] = self.metadata['performance_metrics']
        
        return info
