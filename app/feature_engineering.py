"""
Real-time feature engineering for processing time prediction
"""
import os
import json
import time
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import numpy as np
import redis
from collections import defaultdict, deque


class FeatureBuffer:
    """
    Manages a time-based sliding window of metrics in Redis for real-time feature engineering
    
    The buffer stores individual request metrics (processing time, status code, etc.)
    with automatic expiration based on time rather than count. This ensures consistent
    time coverage regardless of traffic patterns.
    """
    
    def __init__(self, redis_client: redis.Redis, magic_key: str, buffer_duration_ms: int = 120000):
        """
        Initialize the feature buffer
        
        Args:
            redis_client: Redis connection
            magic_key: Service identifier (1000, 0100, 0010, 0001)
            buffer_duration_ms: How long to keep metrics in buffer (milliseconds)
                               Default is 120000ms (2 minutes) to ensure enough data
                               for lag features and moving averages
        """
        self.redis = redis_client
        self.magic_key = magic_key
        self.service_id = self._get_service_id(magic_key)
        self.buffer_duration_ms = buffer_duration_ms
        
        # Pod awareness for Kubernetes multi-pod deployments
        self.pod_name = os.getenv('MY_POD_NAME', 'single-instance')
        
        # Convert to seconds for Redis TTL (add 10s buffer for safety)
        self.ttl_seconds = (buffer_duration_ms // 1000) + 10
        
    def _get_service_id(self, magic_key: str) -> str:
        """Map MAGIC_KEY to service_id"""
        service_map = {
            '1000': '1000',  # auth service
            '0100': '0100',  # user service
            '0010': '0010',  # post service
            '0001': '0001',  # comment service
        }
        return service_map.get(magic_key, '0000')
    
    def add_metric(self, timestamp: int, metrics: Dict[str, Any]):
        """
        Add a new metric to the buffer with multi-pod support
        
        For Kubernetes: Each pod appends its metrics without overwriting others
        
        Args:
            timestamp: Unix timestamp in milliseconds
            metrics: Dict containing processing_time, status_code, etc.
        """
        # Add pod name to metrics for tracking
        metrics['pod_name'] = self.pod_name
        
        # Use list to support multiple pods writing to same timestamp
        # Key includes timestamp for grouping
        list_key = f"feature_list:{self.service_id}:{timestamp}"
        
        # Append to list (doesn't overwrite other pods' data)
        self.redis.lpush(list_key, json.dumps(metrics))
        self.redis.expire(list_key, self.ttl_seconds)
        
        # Also keep individual pod's metric for backward compatibility
        pod_key = f"feature_buffer:{self.service_id}:{self.pod_name}:{timestamp}"
        self.redis.setex(
            pod_key,
            self.ttl_seconds,
            json.dumps(metrics)
        )
        
        # Maintain sorted set of timestamps for efficient range queries
        window_key = f"feature_window:{self.service_id}"
        self.redis.zadd(window_key, {str(timestamp): timestamp})
        
        # Clean up old entries based on time
        self._cleanup_old_entries(window_key, timestamp)
    
    def _cleanup_old_entries(self, window_key: str, current_timestamp: int):
        """Remove entries older than buffer duration"""
        # Calculate cutoff timestamp
        cutoff_timestamp = current_timestamp - self.buffer_duration_ms
        
        # Remove entries older than cutoff
        self.redis.zremrangebyscore(window_key, 0, cutoff_timestamp)
    
    def get_recent_metrics(self, duration_ms: int = None, max_count: int = None) -> List[Dict[str, Any]]:
        """
        Get recent metrics from buffer within time window
        
        Multi-pod aware: Aggregates metrics from all pods at each timestamp
        
        Args:
            duration_ms: How far back to look (milliseconds). Default uses buffer_duration_ms
            max_count: Maximum number of metrics to return (optional limit)
            
        Returns:
            List of metric dictionaries ordered by timestamp (oldest first)
        """
        if duration_ms is None:
            duration_ms = self.buffer_duration_ms
            
        window_key = f"feature_window:{self.service_id}"
        
        # Calculate time range
        current_time = int(time.time() * 1000)
        start_time = current_time - duration_ms
        
        # Get timestamps within time range
        timestamps = self.redis.zrangebyscore(
            window_key, 
            start_time, 
            current_time,
            start=0,
            num=max_count if max_count else -1
        )
        
        metrics = []
        for ts_bytes in timestamps:
            ts = ts_bytes.decode() if isinstance(ts_bytes, bytes) else ts_bytes
            
            # First try to get from list (multi-pod data)
            list_key = f"feature_list:{self.service_id}:{ts}"
            list_data = self.redis.lrange(list_key, 0, -1)
            
            if list_data:
                # Multiple pods' data at this timestamp
                for item in list_data:
                    metric = json.loads(item)
                    metric['timestamp'] = int(ts)
                    metrics.append(metric)
            else:
                # Fallback to single key (backward compatibility)
                # Try both old format and new pod-specific format
                key = f"feature_buffer:{self.service_id}:{ts}"
                data = self.redis.get(key)
                if data:
                    metric = json.loads(data)
                    metric['timestamp'] = int(ts)
                    metrics.append(metric)
                else:
                    # Try pod-specific key
                    pod_key = f"feature_buffer:{self.service_id}:{self.pod_name}:{ts}"
                    data = self.redis.get(pod_key)
                    if data:
                        metric = json.loads(data)
                        metric['timestamp'] = int(ts)
                        metrics.append(metric)
        
        # Sort by timestamp to ensure chronological order
        metrics.sort(key=lambda x: x['timestamp'])
        
        return metrics


class FeatureEngineering:
    """
    Performs real-time feature engineering matching the training pipeline
    """
    
    def __init__(self, magic_key: str):
        self.magic_key = magic_key
        self.service_id = self._get_service_id(magic_key)
        
        # Feature configuration matching prepare_unified_dataset.py
        self.lag_windows = [1, 5, 10]
        self.ma_periods = [5, 15, 30]
        # MUST match exactly the order in prepare_unified_dataset.py lines 65-73
        self.rolling_features = [
            'volume',
            'processing_time_mean',
            'processing_time_median',
            'processing_time_std',
            'processing_time_p95',
            'processing_time_p99',
            'success_rate'
        ]
    
    def _get_service_id(self, magic_key: str) -> str:
        """Map MAGIC_KEY to service_id"""
        service_map = {
            '1000': '1000',  # auth service
            '0100': '0100',  # user service  
            '0010': '0010',  # post service
            '0001': '0001',  # comment service
        }
        return service_map.get(magic_key, '0000')
    
    def aggregate_to_candlestick(self, metrics: List[Dict[str, Any]], 
                                window_ms: int = 60000, 
                                sliding_window: bool = False,
                                custom_window_end: int = None) -> Dict[str, Any]:
        """
        Aggregate raw metrics into candlestick format
        
        Args:
            metrics: List of raw metrics from recent requests
            window_ms: Window size in milliseconds (default: 1 minute)
            sliding_window: If True, creates a sliding window ending at current time
                          If False, uses fixed minute boundaries
            custom_window_end: Custom end time for the window (for sliding windows)
            
        Returns:
            Dict with candlestick features
        """
        if not metrics:
            return self._get_empty_candlestick()
        
        # Determine window boundaries
        if sliding_window:
            # Sliding window: last N milliseconds from now (or custom end)
            window_end = custom_window_end if custom_window_end else int(time.time() * 1000)
            window_start = window_end - window_ms
        else:
            # Fixed window: aligned to minute boundaries
            current_time = int(time.time() * 1000)
            window_start = (current_time // window_ms) * window_ms
            window_end = window_start + window_ms
        
        # Filter metrics for window
        window_metrics = [
            m for m in metrics 
            if m.get('timestamp', 0) >= window_start and m.get('timestamp', 0) < window_end
        ]
        
        if not window_metrics:
            return self._get_empty_candlestick()
        
        # Extract processing times
        processing_times = [m.get('processing_time', 0) for m in window_metrics]
        
        # Calculate candlestick values
        # Always use fixed minute boundary for window_start for consistency
        fixed_window_start = (window_start // window_ms) * window_ms if not sliding_window else window_start
        
        candlestick = {
            'window_start': fixed_window_start,
            'processing_time_open': processing_times[0] if processing_times else 0,
            'processing_time_close': processing_times[-1] if processing_times else 0,
            'processing_time_high': max(processing_times) if processing_times else 0,
            'processing_time_low': min(processing_times) if processing_times else 0,
            'processing_time_mean': np.mean(processing_times) if processing_times else 0,
            'processing_time_median': np.median(processing_times) if processing_times else 0,
            'processing_time_std': np.std(processing_times) if processing_times else 0,
            'processing_time_p95': np.percentile(processing_times, 95) if processing_times else 0,
            'processing_time_p99': np.percentile(processing_times, 99) if processing_times else 0,
            'volume': len(window_metrics),
        }
        
        # Calculate status code rates
        success_count = sum(1 for m in window_metrics if 200 <= m.get('status_code', 0) < 300)
        client_error_count = sum(1 for m in window_metrics if 400 <= m.get('status_code', 0) < 500)
        server_error_count = sum(1 for m in window_metrics if 500 <= m.get('status_code', 0) < 600)
        
        candlestick['success_rate'] = success_count / len(window_metrics) if window_metrics else 0
        candlestick['client_error_rate'] = client_error_count / len(window_metrics) if window_metrics else 0
        candlestick['server_error_rate'] = server_error_count / len(window_metrics) if window_metrics else 0
        
        # Add pod metrics
        candlestick['avg_pods_total'] = np.mean([m.get('total_pods', 1) for m in window_metrics])
        
        return candlestick
    
    def _get_empty_candlestick(self) -> Dict[str, Any]:
        """Return empty candlestick with default values"""
        return {
            'window_start': int(time.time() * 1000),
            'processing_time_open': 0,
            'processing_time_close': 0,
            'processing_time_high': 0,
            'processing_time_low': 0,
            'processing_time_mean': 0,
            'processing_time_median': 0,
            'processing_time_std': 0,
            'processing_time_p95': 0,
            'processing_time_p99': 0,
            'volume': 0,
            'success_rate': 0,
            'client_error_rate': 0,
            'server_error_rate': 0,
            'avg_pods_total': 1,
        }
    
    def calculate_lag_features(self, candlesticks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculate lag features with intelligent fallbacks for insufficient data
        
        Improved fallback strategies:
        - lag_1: Use actual if available, else use current
        - lag_5: Use actual if available, else use oldest available (or current)
        - lag_10: Use actual if available, else use oldest available (or current)
        
        Args:
            candlesticks: List of candlesticks ordered by time (oldest first)
            
        Returns:
            Dict with lag features (always returns all 21 lag features)
        """
        if not candlesticks:
            return {}
        
        current = candlesticks[-1] if candlesticks else {}
        lag_features = {}
        data_points = len(candlesticks)
        
        for lag in self.lag_windows:
            for feature in self.rolling_features:
                feature_name = f'{feature}_lag_{lag}'
                
                if feature in current:
                    if data_points > lag:
                        # Sufficient data: use exact lag
                        lag_features[feature_name] = candlesticks[-lag-1].get(feature, current[feature])
                    else:
                        # Insufficient data: use best available approximation
                        if data_points > 1:
                            # Use the oldest available data point
                            # This gives us the best approximation of "past" data
                            lag_features[feature_name] = candlesticks[0].get(feature, current[feature])
                        else:
                            # Only have current data: use current value
                            # This ensures the model can still make predictions
                            lag_features[feature_name] = current.get(feature, 0)
                else:
                    # Feature not available
                    lag_features[feature_name] = 0
        
        return lag_features
    
    def calculate_moving_averages(self, candlesticks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculate moving averages and exponential moving averages
        
        Args:
            candlesticks: List of candlesticks ordered by time (oldest first)
            
        Returns:
            Dict with MA and EMA features
        """
        if not candlesticks:
            return {}
        
        ma_features = {}
        current = candlesticks[-1] if candlesticks else {}
        
        for period in self.ma_periods:
            for feature in self.rolling_features:
                if feature in current:
                    # Calculate Simple Moving Average (SMA)
                    if len(candlesticks) >= period:
                        values = [c.get(feature, 0) for c in candlesticks[-period:]]
                        ma_features[f'{feature}_ma_{period}'] = np.mean(values)
                    else:
                        # Not enough data, use average of what we have
                        values = [c.get(feature, 0) for c in candlesticks]
                        ma_features[f'{feature}_ma_{period}'] = np.mean(values)
                    
                    # Calculate Exponential Moving Average (EMA)
                    # EMA requires iterative calculation through the time series
                    ma_features[f'{feature}_ema_{period}'] = self._calculate_ema(
                        candlesticks, feature, period
                    )
        
        return ma_features
    
    def _calculate_ema(self, candlesticks: List[Dict[str, Any]], feature: str, period: int) -> float:
        """
        Calculate EMA with immediate availability (works from 1st data point)
        
        Improved fallback strategy:
        - 1 data point: Use that value as EMA
        - 2-period data points: Use adaptive alpha for faster convergence
        - period+ data points: Standard EMA calculation
        
        This ensures predictions work immediately while gradually improving accuracy
        
        Args:
            candlesticks: Time series data (oldest first)
            feature: Feature name to calculate EMA for
            period: EMA period
            
        Returns:
            EMA value at the last timestamp
        """
        if not candlesticks:
            return 0.0
        
        data_points = len(candlesticks)
        
        # Even with 1 data point, return a value
        if data_points == 1:
            return candlesticks[0].get(feature, 0)
        
        # Adaptive alpha based on available data
        # This ensures smooth transition as more data becomes available
        if data_points < period:
            # Scale alpha based on data availability
            # More aggressive smoothing with less data (higher alpha)
            # This helps the EMA converge faster to meaningful values
            effective_period = max(2, min(data_points, period))
            alpha = 2.0 / (effective_period + 1)
        else:
            # Standard alpha for full data
            alpha = 2.0 / (period + 1)
        
        # Initialize EMA with first value
        ema = candlesticks[0].get(feature, 0)
        
        # Calculate EMA iteratively through all available data
        for i in range(1, data_points):
            value = candlesticks[i].get(feature, 0)
            ema = alpha * value + (1 - alpha) * ema
        
        return ema
    
    def get_service_encoding(self) -> Dict[str, int]:
        """Get one-hot encoding for service type
        
        Note: This is only used in 'Merge' mode where features from all services
        are combined. For 'Single' mode, this returns empty dict.
        """
        # Single mode: No service encoding needed
        return {}
    
    def extract_features_for_current_minute(self, recent_metrics: List[Dict[str, Any]], 
                                           historical_candlesticks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Extract features for the current incomplete minute using historical data
        
        This is used when you want to make a prediction before the current minute completes.
        It aggregates the current incomplete minute and combines with historical candlesticks.
        
        Args:
            recent_metrics: Recent raw metrics from buffer (current incomplete minute)
            historical_candlesticks: Historical completed candlesticks (at least 60)
            
        Returns:
            Dict with 77 features for predicting remainder of current minute
        """
        if not historical_candlesticks:
            return {}
        
        # Aggregate current incomplete minute with fixed boundaries
        current_time = int(time.time() * 1000)
        current_window_start = (current_time // 60000) * 60000
        
        # Filter metrics for current minute only
        current_minute_metrics = [
            m for m in recent_metrics 
            if m.get('timestamp', 0) >= current_window_start
        ]
        
        if current_minute_metrics:
            # Create candlestick for current incomplete minute
            current_candlestick = self.aggregate_to_candlestick(
                current_minute_metrics,
                window_ms=60000,
                sliding_window=False  # Use fixed boundaries
            )
            # Combine with historical
            all_candlesticks = historical_candlesticks + [current_candlestick]
        else:
            # No data for current minute yet, use historical only
            all_candlesticks = historical_candlesticks
        
        # Extract features
        return self._extract_features_from_candlesticks(all_candlesticks)
    
    def extract_features(self, recent_metrics: List[Dict[str, Any]], 
                         historical_candlesticks: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Extract all features needed for prediction (Single mode) - Fixed window version
        
        Important: Features are extracted to predict the NEXT minute's processing_time_mean,
        not the current minute. This matches the training data preparation where:
        - Features come from time T
        - Prediction target is processing_time_mean at time T+1
        
        Args:
            recent_metrics: Recent raw metrics from buffer (for incomplete current window)
            historical_candlesticks: Historical completed candlesticks for feature extraction
            
        Returns:
            Dict with 77 features ready for model input to predict next minute
        """
        # If we don't have any historical candlesticks, we can't make a prediction
        if not historical_candlesticks or len(historical_candlesticks) == 0:
            # Return empty features or use current metrics as fallback
            current_candlestick = self.aggregate_to_candlestick(recent_metrics)
            historical_candlesticks = [current_candlestick]
        
        return self._extract_features_from_candlesticks(historical_candlesticks)
    
    def _extract_features_from_candlesticks(self, candlesticks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Internal method to extract features from a list of candlesticks
        
        Handles cold start scenarios gracefully:
        - No data: Returns bootstrap features
        - Limited data: Uses fallback calculations
        - Sufficient data: Standard feature extraction
        
        Args:
            candlesticks: List of candlesticks ordered chronologically
            
        Returns:
            Dict with 77 features (always complete)
        """
        # Cold start: No candlesticks at all
        if not candlesticks:
            return self._get_bootstrap_features()
        
        # Use the LAST candlestick as our "current" for feature extraction
        # This represents time T, and we're predicting for time T+1
        current_candlestick = candlesticks[-1]
        
        # Start with base features from the last candlestick (14 features)
        features = {
            'window_start': current_candlestick['window_start'],
            'processing_time_open': current_candlestick['processing_time_open'],
            'processing_time_close': current_candlestick['processing_time_close'],
            'processing_time_high': current_candlestick['processing_time_high'],
            'processing_time_low': current_candlestick['processing_time_low'],
            'processing_time_mean': current_candlestick['processing_time_mean'],
            'processing_time_median': current_candlestick['processing_time_median'],
            'processing_time_std': current_candlestick['processing_time_std'],
            'processing_time_p95': current_candlestick['processing_time_p95'],
            'processing_time_p99': current_candlestick['processing_time_p99'],
            'volume': current_candlestick['volume'],
            'avg_pods_total': current_candlestick['avg_pods_total'],
            'success_rate': current_candlestick['success_rate'],
            'client_error_rate': current_candlestick['client_error_rate'],
            'server_error_rate': current_candlestick['server_error_rate'],
        }
        
        # Add lag features (21 features)
        # These look at T-1, T-5, T-10 relative to our current candlestick at time T
        lag_features = self.calculate_lag_features(candlesticks)
        features.update(lag_features)
        
        # Add moving averages (42 features)
        # These are calculated using historical data up to time T
        ma_features = self.calculate_moving_averages(candlesticks)
        features.update(ma_features)
        
        # Single mode: No service encoding
        # Total: 14 + 21 + 42 = 77 features
        
        return features
    
    def get_feature_vector(self, features: Dict[str, Any], feature_names: List[str] = None) -> np.ndarray:
        """
        Convert feature dict to numpy array in correct order for model input
        
        Args:
            features: Dict of features
            feature_names: Optional list of feature names in correct order
            
        Returns:
            Numpy array of features
        """
        if feature_names is None:
            # Use default order from training
            feature_names = self.get_default_feature_order()
        
        vector = []
        for name in feature_names:
            vector.append(features.get(name, 0))
        
        return np.array(vector)
    
    def _get_bootstrap_features(self) -> Dict[str, Any]:
        """
        Generate bootstrap features for cold start scenarios
        
        Uses service-specific defaults based on dataset_summary.json statistics:
        - Auth (1000): mean=42.9ms, std=23.3ms
        - User (0100): mean=72.1ms, std=10.5ms
        - Post (0010): mean=79.7ms, std=15.6ms
        - Comment (0001): mean=79.7ms, std=23.3ms
        
        Returns:
            Dict with 77 bootstrap features
        """
        # Service-specific defaults based on historical averages
        service_defaults = {
            '1000': {'mean': 42.9, 'std': 23.3, 'volume': 319},  # Auth
            '0100': {'mean': 72.1, 'std': 10.5, 'volume': 96},   # User
            '0010': {'mean': 79.7, 'std': 15.6, 'volume': 112},  # Post
            '0001': {'mean': 79.7, 'std': 23.3, 'volume': 80},   # Comment
        }
        
        defaults = service_defaults.get(self.service_id, {
            'mean': 60.0, 'std': 20.0, 'volume': 100
        })
        
        # Base features (14) - use service-specific defaults
        base_mean = defaults['mean']
        base_std = defaults['std']
        base_median = base_mean * 0.95  # Slightly lower than mean (typical for response times)
        base_p95 = base_mean + 1.645 * base_std
        base_p99 = base_mean + 2.326 * base_std
        base_volume = defaults['volume'] // 60  # Per minute
        
        features = {
            'window_start': int(time.time() * 1000) // 60000 * 60000,
            'processing_time_open': base_mean,
            'processing_time_close': base_mean,
            'processing_time_high': base_mean + base_std,
            'processing_time_low': max(10, base_mean - base_std),
            'processing_time_mean': base_mean,
            'processing_time_median': base_median,
            'processing_time_std': base_std,
            'processing_time_p95': base_p95,
            'processing_time_p99': base_p99,
            'volume': base_volume,
            'avg_pods_total': 2.0,  # Reasonable default
            'success_rate': 0.95,   # Optimistic default
            'client_error_rate': 0.03,
            'server_error_rate': 0.02,
        }
        
        # Lag features (21) - use consistent values matching rolling_features order
        for lag in self.lag_windows:
            for feature in self.rolling_features:
                if feature == 'volume':
                    features[f'{feature}_lag_{lag}'] = base_volume
                elif feature == 'processing_time_mean':
                    features[f'{feature}_lag_{lag}'] = base_mean
                elif feature == 'processing_time_median':
                    features[f'{feature}_lag_{lag}'] = base_median
                elif feature == 'processing_time_std':
                    features[f'{feature}_lag_{lag}'] = base_std
                elif feature == 'processing_time_p95':
                    features[f'{feature}_lag_{lag}'] = base_p95
                elif feature == 'processing_time_p99':
                    features[f'{feature}_lag_{lag}'] = base_p99
                elif feature == 'success_rate':
                    features[f'{feature}_lag_{lag}'] = 0.95
        
        # MA and EMA features (42) - use consistent values
        for period in self.ma_periods:
            for feature in self.rolling_features:
                if feature == 'volume':
                    ma_value = base_volume
                elif feature == 'processing_time_mean':
                    ma_value = base_mean
                elif feature == 'processing_time_median':
                    ma_value = base_median
                elif feature == 'processing_time_std':
                    ma_value = base_std
                elif feature == 'processing_time_p95':
                    ma_value = base_p95
                elif feature == 'processing_time_p99':
                    ma_value = base_p99
                elif feature == 'success_rate':
                    ma_value = 0.95
                else:
                    ma_value = base_mean  # Fallback
                
                features[f'{feature}_ma_{period}'] = ma_value
                features[f'{feature}_ema_{period}'] = ma_value
        
        return features
    
    def get_default_feature_order(self) -> List[str]:
        """Get default feature order matching the training pipeline (Single mode)
        
        Returns exactly 77 features for Single mode:
        - 14 base features
        - 21 lag features (7 rolling features × 3 lag windows)
        - 21 MA features (7 rolling features × 3 periods)
        - 21 EMA features (7 rolling features × 3 periods)
        Total: 77 features
        """
        base_features = [
            'processing_time_open',
            'processing_time_close', 
            'processing_time_high',
            'processing_time_low',
            'processing_time_mean',
            'processing_time_median',
            'processing_time_std',
            'processing_time_p95',
            'processing_time_p99',
            'volume',
            'avg_pods_total',
            'success_rate',
            'client_error_rate',
            'server_error_rate'
        ]
        
        # Add lag features (7 × 3 = 21)
        lag_features = []
        for lag in self.lag_windows:
            for feature in self.rolling_features:
                lag_features.append(f'{feature}_lag_{lag}')
        
        # Add MA and EMA features (7 × 3 × 2 = 42)
        ma_features = []
        for period in self.ma_periods:
            for feature in self.rolling_features:
                ma_features.append(f'{feature}_ma_{period}')
                ma_features.append(f'{feature}_ema_{period}')
        
        # Single mode: No service encoding
        # Total: 14 + 21 + 42 = 77 features
        return base_features + lag_features + ma_features
    
    def assess_data_quality(self, candlesticks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Assess the quality of available data for feature extraction
        
        With improved fallbacks, predictions work immediately but improve over time
        
        Returns:
            Dict with quality metrics and recommendations
        """
        if not candlesticks:
            return {
                'status': 'cold_start',
                'candlesticks_available': 0,
                'minimum_optimal': 60,
                'quality_score': 0.0,
                'confidence': 'bootstrap',
                'mode': 'bootstrap_features',
                'prediction_ready': True,  # Always ready with fallbacks
                'recommendation': 'Using service defaults. Predictions available immediately. Accuracy improves with data.'
            }
        
        count = len(candlesticks)
        # Adjusted quality score - more generous for early data
        # Even 1 minute of data gives 0.1 quality
        quality_score = min(1.0, 0.1 + (count / 60.0) * 0.9)
        
        # Determine status and confidence with improved fallbacks
        if count == 1:
            status = 'initial_data'
            confidence = 'low'
            mode = 'basic_features'
            recommendation = f'First data point received. Basic predictions active. Accuracy improving rapidly.'
        elif count < 5:
            status = 'early_data'
            confidence = 'low-medium'
            mode = 'adaptive_calculation'
            recommendation = f'Early data ({count} min). All features calculated with adaptive methods. Good for trends.'
        elif count < 10:
            status = 'building_history'
            confidence = 'medium'
            mode = 'improving_accuracy'
            recommendation = f'Building history ({count} min). Most lag features accurate. EMA converging.'
        elif count < 30:
            status = 'good_coverage'
            confidence = 'medium-high'
            mode = 'near_optimal'
            recommendation = f'Good coverage ({count} min). All short-term features accurate. Long-term improving.'
        elif count < 60:
            status = 'excellent_coverage'
            confidence = 'high'
            mode = 'highly_accurate'
            recommendation = f'Excellent data ({count} min). Nearly optimal. Full accuracy in {60-count} minutes.'
        else:
            status = 'full_data'
            confidence = 'very_high'
            mode = 'optimal'
            recommendation = 'Full historical data. Optimal prediction accuracy achieved.'
        
        # With improved fallbacks, all features are always calculated
        # They just improve in accuracy over time
        features_info = {
            'lag_features': 'accurate' if count >= 10 else 'approximated',
            'ma_5_features': 'accurate' if count >= 5 else 'calculated_with_available',
            'ma_15_features': 'accurate' if count >= 15 else 'calculated_with_available',
            'ma_30_features': 'accurate' if count >= 30 else 'calculated_with_available',
            'ema_features': 'converged' if count >= 30 else 'converging'
        }
        
        return {
            'status': status,
            'candlesticks_available': count,
            'minimum_optimal': 60,
            'quality_score': round(quality_score, 2),
            'confidence': confidence,
            'mode': mode,
            'prediction_ready': True,  # Always ready
            'features_info': features_info,
            'recommendation': recommendation
        }


class CandlestickAggregator:
    """
    Aggregates metrics over time windows and stores candlesticks in Redis
    
    Maintains a history of candlesticks for proper EMA calculation and feature extraction.
    Stores at least 60 candlesticks to ensure sufficient data for:
    - EMA-30 calculation (needs 30+ historical points for convergence)
    - Lag-10 features (needs 10 historical candlesticks)
    - MA-30 calculation (needs 30 historical candlesticks)
    """
    
    def __init__(self, redis_client: redis.Redis, magic_key: str, 
                 window_ms: int = 60000, 
                 min_history_size: int = 60,
                 max_history_size: int = 100):
        """
        Initialize the candlestick aggregator
        
        Args:
            redis_client: Redis connection
            magic_key: Service identifier
            window_ms: Candlestick window size (default: 60000ms = 1 minute)
            min_history_size: Minimum candlesticks to keep for EMA calculation (default: 60)
            max_history_size: Maximum candlesticks to keep (default: 100)
        """
        self.redis = redis_client
        self.magic_key = magic_key
        self.window_ms = window_ms
        self.service_id = self._get_service_id(magic_key)
        self.current_window_metrics = []
        self.current_window_start = None
        self.min_history_size = min_history_size
        self.max_history_size = max_history_size
        
        # TTL for candlesticks: keep for 2 hours
        self.candlestick_ttl = 7200
        
    def _get_service_id(self, magic_key: str) -> str:
        """Map MAGIC_KEY to service_id"""
        service_map = {
            '1000': '1000',
            '0100': '0100',
            '0010': '0010',
            '0001': '0001',
        }
        return service_map.get(magic_key, '0000')
    
    def add_request_metric(self, processing_time: int, status_code: int, 
                           total_pods: int, timestamp: int = None):
        """
        Add a request metric and check if window should be aggregated
        
        Args:
            processing_time: Request processing time in ms
            status_code: HTTP status code
            total_pods: Total number of pods
            timestamp: Unix timestamp in ms (default: current time)
        """
        if timestamp is None:
            timestamp = int(time.time() * 1000)
        
        window_start = (timestamp // self.window_ms) * self.window_ms
        
        # Check if we need to aggregate and store previous window
        if self.current_window_start is not None and window_start != self.current_window_start:
            self._aggregate_and_store_window()
            self.current_window_metrics = []
        
        self.current_window_start = window_start
        self.current_window_metrics.append({
            'processing_time': processing_time,
            'status_code': status_code,
            'total_pods': total_pods,
            'timestamp': timestamp
        })
    
    def _aggregate_and_store_window(self):
        """Aggregate current window metrics and store as candlestick"""
        if not self.current_window_metrics:
            return
        
        fe = FeatureEngineering(self.magic_key)
        # Use fixed window boundaries (not sliding)
        candlestick = fe.aggregate_to_candlestick(
            self.current_window_metrics, 
            self.window_ms,
            sliding_window=False  # Always use fixed minute boundaries
        )
        
        # Store candlestick in Redis with TTL
        key = f"candlestick:{self.service_id}:{self.current_window_start}"
        self.redis.setex(key, self.candlestick_ttl, json.dumps(candlestick))
        
        # Add to sorted set for ordering
        candlestick_key = f"candlesticks:{self.service_id}"
        self.redis.zadd(candlestick_key, {str(self.current_window_start): self.current_window_start})
        
        # Maintain history size between min and max
        total = self.redis.zcard(candlestick_key)
        if total > self.max_history_size:
            # Remove oldest entries but keep at least min_history_size
            to_remove = total - self.max_history_size
            self.redis.zremrangebyrank(candlestick_key, 0, to_remove - 1)
    
    def get_historical_candlesticks(self, count: int = None) -> List[Dict[str, Any]]:
        """
        Get historical candlesticks from Redis
        
        Args:
            count: Number of candlesticks to retrieve. 
                  If None, returns at least min_history_size (60) for proper EMA calculation
            
        Returns:
            List of candlestick dicts ordered by time (oldest first)
        """
        if count is None:
            count = max(self.min_history_size, 60)  # Ensure at least 60 for EMA
        
        candlestick_key = f"candlesticks:{self.service_id}"
        timestamps = self.redis.zrevrange(candlestick_key, 0, count - 1)
        
        candlesticks = []
        for ts_bytes in timestamps:
            ts = ts_bytes.decode() if isinstance(ts_bytes, bytes) else ts_bytes
            key = f"candlestick:{self.service_id}:{ts}"
            data = self.redis.get(key)
            if data:
                candlestick = json.loads(data)
                candlesticks.append(candlestick)
        
        return list(reversed(candlesticks))  # Return in chronological order
