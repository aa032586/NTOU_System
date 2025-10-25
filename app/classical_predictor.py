"""
Classical Statistical Predictor for Processing Time

Uses traditional time-series analysis methods instead of ML:
- Weighted Moving Average (WMA)
- Exponential Smoothing
- Trend Analysis (Linear Regression)
- Variance-based Confidence Intervals
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class ClassicalPredictor:
    """
    Classical statistical predictor using time-series analysis
    
    Methods:
    1. Weighted Moving Average - Recent data gets more weight
    2. Trend Detection - Linear regression to capture momentum
    3. Variance Analysis - For confidence intervals
    4. Adaptive Weighting - Adjusts based on data stability
    """
    
    def __init__(self):
        # Configuration for different prediction components
        self.wma_weights = {
            # Weights for different lookback periods (most recent first)
            1: 0.35,   # Current/last minute
            2: 0.25,   # 2 minutes ago
            3: 0.15,   # 3 minutes ago
            5: 0.10,   # 5 minutes ago
            10: 0.08,  # 10 minutes ago
            15: 0.05,  # 15 minutes ago
            30: 0.02   # 30 minutes ago
        }
        
        # Trend analysis window
        self.trend_window = 5  # Last 5 minutes for trend
        
        # Confidence multipliers
        self.confidence_levels = {
            'high': 1.0,      # < 1 std dev
            'medium': 1.5,    # 1-1.5 std dev
            'low': 2.0        # > 2 std dev
        }
    
    def predict(self, candlesticks: List[Dict[str, Any]], 
                current_metrics: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Make a classical prediction using statistical methods
        
        Args:
            candlesticks: Historical candlestick data (oldest first)
            current_metrics: Optional current minute metrics for realtime prediction
            
        Returns:
            Dict with prediction, confidence interval, and methodology
        """
        if not candlesticks:
            return self._get_default_prediction("No historical data")
        
        # Extract processing time series
        processing_times = [c.get('processing_time_mean', 0) for c in candlesticks]
        volumes = [c.get('volume', 1) for c in candlesticks]
        
        # Filter out zeros and invalid values
        valid_data = [(pt, vol) for pt, vol in zip(processing_times, volumes) if pt > 0]
        if not valid_data:
            return self._get_default_prediction("No valid processing time data")
        
        processing_times, volumes = zip(*valid_data)
        processing_times = list(processing_times)
        volumes = list(volumes)
        
        # Components of the prediction
        components = {}
        
        # 1. Weighted Moving Average (base prediction)
        wma_prediction = self._calculate_wma(processing_times, volumes)
        components['weighted_average'] = wma_prediction
        
        # 2. Trend Component
        trend_adjustment = self._calculate_trend(processing_times)
        components['trend'] = trend_adjustment
        
        # 3. Seasonality/Pattern Detection (simplified - hour of day effect)
        seasonal_adjustment = self._calculate_seasonal_adjustment(candlesticks)
        components['seasonal'] = seasonal_adjustment
        
        # 4. Volatility Adjustment
        volatility_factor = self._calculate_volatility_factor(processing_times)
        components['volatility_factor'] = volatility_factor
        
        # 5. If current metrics provided (realtime), adjust for current minute
        if current_metrics:
            current_adjustment = self._calculate_current_minute_adjustment(
                current_metrics, processing_times[-1] if processing_times else 50.0
            )
            components['current_adjustment'] = current_adjustment
        else:
            current_adjustment = 0
        
        # Combine components
        base_prediction = wma_prediction + trend_adjustment + seasonal_adjustment + current_adjustment
        
        # Apply volatility dampening (reduce extreme predictions)
        prediction = self._apply_volatility_dampening(base_prediction, processing_times, volatility_factor)
        
        # Calculate confidence interval
        confidence_interval = self._calculate_confidence_interval(
            prediction, processing_times, volatility_factor
        )
        
        # Determine confidence level
        std_dev = np.std(processing_times[-10:]) if len(processing_times) >= 10 else np.std(processing_times)
        confidence_score = self._calculate_confidence_score(
            len(processing_times), std_dev, volatility_factor
        )
        
        return {
            'prediction': round(prediction, 2),
            'unit': 'milliseconds',
            'confidence': {
                'score': confidence_score,
                'level': self._get_confidence_level(confidence_score),
                'interval': confidence_interval
            },
            'methodology': {
                'approach': 'Classical Statistical Analysis',
                'components': components,
                'data_points_used': len(processing_times),
                'weights': 'Exponentially decaying with recency'
            }
        }
    
    def _calculate_wma(self, processing_times: List[float], volumes: List[float]) -> float:
        """
        Calculate Weighted Moving Average with adaptive weights
        
        Recent data gets more weight, adjusted by volume
        """
        if not processing_times:
            return 50.0  # Default
        
        weighted_sum = 0
        weight_sum = 0
        
        # Work backwards from most recent
        for lookback, weight in self.wma_weights.items():
            idx = -lookback
            if abs(idx) <= len(processing_times):
                # Adjust weight by relative volume (higher volume = more reliable)
                volume_factor = 1.0
                if abs(idx) <= len(volumes):
                    avg_volume = np.mean(volumes[-30:]) if len(volumes) >= 30 else np.mean(volumes)
                    if avg_volume > 0:
                        volume_factor = min(2.0, volumes[idx] / avg_volume)
                
                adjusted_weight = weight * volume_factor
                weighted_sum += processing_times[idx] * adjusted_weight
                weight_sum += adjusted_weight
        
        if weight_sum == 0:
            return processing_times[-1]
        
        return weighted_sum / weight_sum
    
    def _calculate_trend(self, processing_times: List[float]) -> float:
        """
        Calculate trend using linear regression on recent points
        
        Returns adjustment value to add to base prediction
        """
        if len(processing_times) < 3:
            return 0.0
        
        # Use last trend_window points
        window = min(self.trend_window, len(processing_times))
        recent = processing_times[-window:]
        
        # Simple linear regression
        x = np.arange(window)
        y = np.array(recent)
        
        # Calculate slope
        slope = np.polyfit(x, y, 1)[0]
        
        # Project one step forward
        # But dampen the trend to avoid overshooting
        trend_adjustment = slope * 0.5  # Conservative trend following
        
        # Cap the adjustment to prevent extreme extrapolation
        max_adjustment = np.std(recent) * 0.5 if len(recent) > 1 else 5.0
        return np.clip(trend_adjustment, -max_adjustment, max_adjustment)
    
    def _calculate_seasonal_adjustment(self, candlesticks: List[Dict[str, Any]]) -> float:
        """
        Simple seasonal adjustment based on time patterns
        
        In practice, this could detect daily/hourly patterns
        For now, simplified implementation
        """
        if not candlesticks:
            return 0.0
        
        # Get current hour (from last candlestick)
        last_timestamp = candlesticks[-1].get('window_start', 0)
        if last_timestamp:
            hour = datetime.fromtimestamp(last_timestamp / 1000).hour
            
            # Simple hour-of-day adjustment (example pattern)
            # Peak hours (9-11, 14-16) might have higher load
            if 9 <= hour <= 11 or 14 <= hour <= 16:
                return 2.0  # Slight increase during peak
            elif 0 <= hour <= 6:
                return -3.0  # Lower during night
        
        return 0.0
    
    def _calculate_volatility_factor(self, processing_times: List[float]) -> float:
        """
        Calculate volatility factor for confidence and dampening
        
        Higher volatility = less confident predictions
        """
        if len(processing_times) < 2:
            return 1.0
        
        recent = processing_times[-10:] if len(processing_times) >= 10 else processing_times
        
        # Coefficient of variation (CV)
        mean = np.mean(recent)
        std = np.std(recent)
        
        if mean == 0:
            return 1.0
        
        cv = std / mean
        
        # Convert to factor (0.5 = very stable, 2.0 = very volatile)
        volatility_factor = 0.5 + min(1.5, cv * 3)
        
        return volatility_factor
    
    def _calculate_current_minute_adjustment(self, current_metrics: List[Dict[str, Any]], 
                                            last_mean: float) -> float:
        """
        Adjust prediction based on current incomplete minute data
        
        If current minute is trending differently, adjust accordingly
        """
        if not current_metrics:
            return 0.0
        
        # Calculate current minute's mean so far
        current_times = [m.get('processing_time', 0) for m in current_metrics if m.get('processing_time', 0) > 0]
        
        if not current_times:
            return 0.0
        
        current_mean = np.mean(current_times)
        
        # How much does current differ from last complete minute?
        deviation = current_mean - last_mean
        
        # Weight by how much of the minute has elapsed
        # (More elapsed = more confident in the deviation)
        if current_metrics:
            first_ts = current_metrics[0].get('timestamp', 0)
            last_ts = current_metrics[-1].get('timestamp', 0)
            elapsed_ratio = min(1.0, (last_ts - first_ts) / 60000)
        else:
            elapsed_ratio = 0.5
        
        # Apply weighted adjustment
        adjustment = deviation * elapsed_ratio * 0.3  # Conservative adjustment
        
        return adjustment
    
    def _apply_volatility_dampening(self, prediction: float, historical: List[float], 
                                   volatility_factor: float) -> float:
        """
        Dampen extreme predictions based on volatility
        
        High volatility = pull prediction closer to median
        """
        if not historical:
            return prediction
        
        median = np.median(historical[-10:]) if len(historical) >= 10 else np.median(historical)
        
        # Higher volatility = stronger pull to median
        dampening_strength = min(0.5, (volatility_factor - 1.0) * 0.3)
        
        dampened = prediction * (1 - dampening_strength) + median * dampening_strength
        
        return dampened
    
    def _calculate_confidence_interval(self, prediction: float, historical: List[float], 
                                      volatility_factor: float) -> Dict[str, float]:
        """
        Calculate confidence interval based on historical variance
        """
        if len(historical) < 2:
            # Wide interval for limited data
            margin = prediction * 0.3
            return {
                'lower': round(max(0, prediction - margin), 2),
                'upper': round(prediction + margin, 2),
                'confidence_level': '68%'  # 1 sigma
            }
        
        recent = historical[-10:] if len(historical) >= 10 else historical
        std = np.std(recent)
        
        # Adjust interval by volatility
        interval_multiplier = 1.0 * volatility_factor
        margin = std * interval_multiplier
        
        return {
            'lower': round(max(0, prediction - margin), 2),
            'upper': round(prediction + margin, 2),
            'confidence_level': '68%' if volatility_factor < 1.5 else '50%'
        }
    
    def _calculate_confidence_score(self, data_points: int, std_dev: float, 
                                   volatility_factor: float) -> float:
        """
        Calculate confidence score (0-1) based on data quality
        """
        # More data = higher confidence
        data_score = min(1.0, data_points / 60)  # Max confidence at 60+ points
        
        # Lower volatility = higher confidence  
        volatility_score = max(0, 1.0 - (volatility_factor - 0.5) / 2.0)
        
        # Lower std dev relative to mean = higher confidence
        stability_score = max(0, 1.0 - min(1.0, std_dev / 100))  # Assuming 100ms is high variance
        
        # Weighted combination
        confidence = (data_score * 0.4 + volatility_score * 0.3 + stability_score * 0.3)
        
        return round(confidence, 2)
    
    def _get_confidence_level(self, score: float) -> str:
        """Convert confidence score to level"""
        if score >= 0.8:
            return 'high'
        elif score >= 0.5:
            return 'medium'
        else:
            return 'low'
    
    def _get_default_prediction(self, reason: str) -> Dict[str, Any]:
        """Return default prediction when data is insufficient"""
        return {
            'prediction': 50.0,  # Default baseline
            'unit': 'milliseconds',
            'confidence': {
                'score': 0.1,
                'level': 'low',
                'interval': {
                    'lower': 20.0,
                    'upper': 100.0,
                    'confidence_level': '50%'
                }
            },
            'methodology': {
                'approach': 'Default (insufficient data)',
                'reason': reason,
                'components': {},
                'data_points_used': 0
            }
        }


class NaiveClassicalPredictor:
    """
    Extremely simple baseline to make ML improvements clear.
    
    Strategy:
    - If realtime metrics provided: predict their simple mean so far.
    - Else: predict last complete minute's processing_time_mean (persistence).
    - Else: fallback to fixed default.
    
    Confidence is intentionally low with a wide interval.
    """
    
    def __init__(self, default_ms: float = 50.0):
        self.default_ms = default_ms
    
    def predict(self, candlesticks: List[Dict[str, Any]], 
                current_metrics: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        # Realtime naive average if current metrics available
        if current_metrics:
            current_times = [m.get('processing_time', 0) for m in current_metrics if m.get('processing_time', 0) > 0]
            if current_times:
                pred = float(np.mean(current_times))
                return self._package(pred, source='current_minute_mean', points=len(current_times))
        
        # Persistence: last complete minute mean
        if candlesticks:
            last_mean = candlesticks[-1].get('processing_time_mean', self.default_ms)
            return self._package(float(last_mean), source='last_minute_mean', points=len(candlesticks))
        
        # Fallback
        return self._package(self.default_ms, source='default', points=0)
    
    def _package(self, prediction: float, source: str, points: int) -> Dict[str, Any]:
        margin = max(15.0, prediction * 0.4)
        return {
            'prediction': round(prediction, 2),
            'unit': 'milliseconds',
            'confidence': {
                'score': 0.2,
                'level': 'low',
                'interval': {
                    'lower': round(max(0, prediction - margin), 2),
                    'upper': round(prediction + margin, 2),
                    'confidence_level': '50%'
                }
            },
            'methodology': {
                'approach': 'Naive baseline',
                'source': source,
                'data_points_used': points
            }
        }