import os
import time
import random
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, JSONResponse
from fastapi.background import BackgroundTasks

import app.routers as routers
from app.database import SessionLocal
from app.models import Log
from app.utils import simulated_error, get_redis_client, get_hostname
from app.feature_engineering import (
    FeatureBuffer, 
    FeatureEngineering, 
    CandlestickAggregator
)
from app.model_predictor import ModelPredictor
from app.classical_predictor import ClassicalPredictor, NaiveClassicalPredictor

# drop_all_tables(engine)
# create_all_tables(engine)

MAGIC_KEY = os.getenv("MAGIC_KEY")
assert MAGIC_KEY is not None and len(MAGIC_KEY) == 4, "MAGIC_KEY is not set"
assert all([x in ["0", "1"] for x in MAGIC_KEY]), "MAGIC_KEY should only contain 0s and 1s"
assert MAGIC_KEY.count("1") == 1, "Only one 1 should be present in MAGIC_KEY"

# Feature engineering configuration
ENABLE_FEATURE_ENGINEERING = os.getenv("ENABLE_FEATURE_ENGINEERING", "true").lower() == "true"
FEATURE_WINDOW_MS = int(os.getenv("FEATURE_WINDOW_MS", "60000"))  # Default: 1 minute


@asynccontextmanager
async def lifespan(app: FastAPI):
    redis_client = get_redis_client()
    hostname = get_hostname()
    redis_client.set(hostname, 0)
    
    # Initialize feature engineering components
    app.state.feature_buffer = FeatureBuffer(redis_client, MAGIC_KEY)
    app.state.feature_engineering = FeatureEngineering(MAGIC_KEY)
    app.state.candlestick_aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
    
    # Initialize model predictor
    app.state.model_predictor = ModelPredictor()
    
    # Initialize classical predictor
    app.state.classical_predictor = ClassicalPredictor()
    # Initialize naive classical predictor (weaker baseline)
    app.state.naive_classical_predictor = NaiveClassicalPredictor()
    
    redis_client.close()
    yield
    redis_client = get_redis_client()
    redis_client.delete(hostname)
    redis_client.close()


app = FastAPI(
    title="Balancer",
    version="20250927",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get('/')
def read_root():
    return {
        'node_name': os.getenv('MY_NODE_NAME'),
        'pod_name': os.getenv('MY_POD_NAME'),
        'pod_namespace': os.getenv('MY_POD_NAMESPACE'),
        'pod_ip': os.getenv('MY_POD_IP'),
        'pod_service_account': os.getenv('MY_POD_SERVICE_ACCOUNT'),
        'hostname': get_hostname()
    }


@app.get('/features/current')
async def get_current_features():
    """Get features for predicting the NEXT minute's processing time
    
    Uses the last complete candlestick (minute T) to extract features
    for predicting processing_time_mean at minute T+1
    """
    try:
        redis_client = get_redis_client()
        
        # Get recent metrics from buffer (for monitoring, not used in features)
        feature_buffer = FeatureBuffer(redis_client, MAGIC_KEY)
        recent_metrics = feature_buffer.get_recent_metrics()
        
        # Get historical candlesticks (at least 60 for proper EMA calculation)
        aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
        historical_candlesticks = aggregator.get_historical_candlesticks()  # Gets 60+ by default
        
        # Extract features from last complete candlestick to predict next minute (historical only)
        feature_engineering = FeatureEngineering(MAGIC_KEY)
        features = feature_engineering.extract_features(
            [], 
            historical_candlesticks
        )
        
        # Get prediction window info
        last_complete_window = historical_candlesticks[-1]['window_start'] if historical_candlesticks else None
        next_window = (last_complete_window + FEATURE_WINDOW_MS) if last_complete_window else None
        
        # Assess data quality
        data_quality = feature_engineering.assess_data_quality(historical_candlesticks)
        
        # Make automatic prediction if model is available
        prediction = None
        if app.state.model_predictor and app.state.model_predictor.is_loaded:
            features['data_quality'] = data_quality  # Include for confidence calculation
            features['service_id'] = MAGIC_KEY  # Include service ID for context
            prediction = app.state.model_predictor.predict(features, include_confidence=True)
        
        redis_client.close()
        
        return JSONResponse(content={
            'service_id': feature_engineering.service_id,
            'features': features,
            'feature_count': len(features),
            'feature_window': last_complete_window,  # Window these features represent
            'prediction_window': next_window,  # Window we're predicting for
            'recent_metrics_count': len(recent_metrics),
            'historical_candlesticks_count': len(historical_candlesticks),
            'data_quality': data_quality,
            'prediction': prediction  # Automatic prediction added
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/features/buffer')
async def get_feature_buffer():
    """Get raw metrics from feature buffer"""
    try:
        redis_client = get_redis_client()
        
        feature_buffer = FeatureBuffer(redis_client, MAGIC_KEY)
        recent_metrics = feature_buffer.get_recent_metrics()
        
        redis_client.close()
        
        return JSONResponse(content={
            'service_id': feature_buffer.service_id,
            'metrics': recent_metrics,
            'count': len(recent_metrics)
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/features/candlesticks')
async def get_candlesticks(count: int = 30):
    """Get historical candlesticks"""
    try:
        redis_client = get_redis_client()
        
        aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
        candlesticks = aggregator.get_historical_candlesticks(count=count)
        
        redis_client.close()
        
        return JSONResponse(content={
            'service_id': aggregator.service_id,
            'candlesticks': candlesticks,
            'count': len(candlesticks)
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/features/vector')
async def get_feature_vector():
    """Get feature vector ready for model input to predict next minute
    
    Returns a 77-element feature vector extracted from the last complete
    candlestick (minute T) to predict processing_time_mean for minute T+1
    """
    try:
        redis_client = get_redis_client()
        
        # Get historical candlesticks (at least 60 for proper EMA calculation)
        aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
        historical_candlesticks = aggregator.get_historical_candlesticks()  # Gets 60+ by default
        
        if not historical_candlesticks:
            redis_client.close()
            raise HTTPException(
                status_code=503, 
                detail="No historical candlesticks available. Wait for at least one complete minute of data."
            )
        
        # Extract features from last complete minute (historical only)
        feature_engineering = FeatureEngineering(MAGIC_KEY)
        features = feature_engineering.extract_features(
            [],
            historical_candlesticks
        )
        
        # Get feature vector
        feature_names = feature_engineering.get_default_feature_order()
        feature_vector = feature_engineering.get_feature_vector(features, feature_names)
        
        # Calculate which window we're predicting for
        last_complete_window = historical_candlesticks[-1]['window_start']
        next_window_start = last_complete_window + FEATURE_WINDOW_MS
        
        redis_client.close()
        
        # Assess data quality
        data_quality = feature_engineering.assess_data_quality(historical_candlesticks)
        
        return JSONResponse(content={
            'service_id': feature_engineering.service_id,
            'feature_vector': feature_vector.tolist(),
            'feature_names': feature_names,
            'vector_shape': list(feature_vector.shape),
            'extracted_from_window': last_complete_window,
            'predicting_for_window': next_window_start,
            'description': f"Features from minute at {last_complete_window} to predict minute at {next_window_start}",
            'data_quality': data_quality
        })
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/features/realtime')
async def get_realtime_features():
    """Get features for current incomplete minute using fixed boundaries
    
    Extracts features from historical candlesticks plus the current incomplete minute.
    Useful for making predictions before the current minute completes.
    """
    try:
        redis_client = get_redis_client()
        
        # Get recent metrics from buffer for current minute
        feature_buffer = FeatureBuffer(redis_client, MAGIC_KEY)
        recent_metrics = feature_buffer.get_recent_metrics(duration_ms=FEATURE_WINDOW_MS)  # Last window
        
        # Get historical candlesticks (at least 60)
        aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
        historical_candlesticks = aggregator.get_historical_candlesticks()
        
        # Extract features including current incomplete minute
        feature_engineering = FeatureEngineering(MAGIC_KEY)
        features = feature_engineering.extract_features_for_current_minute(
            recent_metrics,
            historical_candlesticks
        )
        
        # Get feature vector
        if features:
            feature_names = feature_engineering.get_default_feature_order()
            feature_vector = feature_engineering.get_feature_vector(features, feature_names)
            
            current_time = int(time.time() * 1000)
            current_window_start = (current_time // FEATURE_WINDOW_MS) * FEATURE_WINDOW_MS
            prediction_end = current_window_start + FEATURE_WINDOW_MS
        else:
            feature_vector = None
            feature_names = None
            current_window_start = None
            prediction_end = None
        
        redis_client.close()
        
        return JSONResponse(content={
            'service_id': feature_engineering.service_id,
            'mode': 'current_minute_incomplete',
            'features': features if features else {},
            'feature_count': len(features) if features else 0,
            'feature_vector': feature_vector.tolist() if feature_vector is not None else None,
            'buffer_metrics_count': len(recent_metrics),
            'historical_candlesticks_count': len(historical_candlesticks),
            'current_minute_start': current_window_start,
            'prediction_window': {
                'start': current_window_start,
                'end': prediction_end,
                'description': f"Predicting remainder of current minute"
            }
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/prediction/next_minute')
async def get_next_minute_prediction_info():
    """Get information about predicting the next minute's processing time
    
    This endpoint shows:
    - What time window we're predicting for
    - Features from the last complete minute
    - Current incomplete minute's progress
    """
    try:
        redis_client = get_redis_client()
        
        # Get historical candlesticks
        aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
        historical_candlesticks = aggregator.get_historical_candlesticks(count=5)
        
        # Get current metrics
        feature_buffer = FeatureBuffer(redis_client, MAGIC_KEY)
        recent_metrics = feature_buffer.get_recent_metrics()
        
        # Current time and windows
        current_time = int(time.time() * 1000)
        current_window_start = (current_time // FEATURE_WINDOW_MS) * FEATURE_WINDOW_MS
        current_window_end = current_window_start + FEATURE_WINDOW_MS
        
        # Get last complete candlestick
        last_complete_candlestick = historical_candlesticks[-1] if historical_candlesticks else None
        
        # Prediction info
        if last_complete_candlestick:
            prediction_window_start = last_complete_candlestick['window_start'] + FEATURE_WINDOW_MS
            prediction_window_end = prediction_window_start + FEATURE_WINDOW_MS
            
            # Check if we're predicting current or future window
            if prediction_window_start == current_window_start:
                prediction_status = "Predicting current incomplete minute"
            elif prediction_window_start < current_window_start:
                prediction_status = "Prediction target already passed (need newer candlestick)"
            else:
                prediction_status = "Predicting future minute"
        else:
            prediction_window_start = None
            prediction_window_end = None
            prediction_status = "No data available for prediction"
        
        redis_client.close()
        
        return JSONResponse(content={
            'service_id': aggregator.service_id,
            'current_time': current_time,
            'current_window': {
                'start': current_window_start,
                'end': current_window_end,
                'progress_ms': current_time - current_window_start,
                'progress_percent': ((current_time - current_window_start) / FEATURE_WINDOW_MS) * 100
            },
            'last_complete_candlestick': {
                'window_start': last_complete_candlestick['window_start'] if last_complete_candlestick else None,
                'processing_time_mean': last_complete_candlestick.get('processing_time_mean', 0) if last_complete_candlestick else None,
                'volume': last_complete_candlestick.get('volume', 0) if last_complete_candlestick else None
            },
            'prediction': {
                'target_window_start': prediction_window_start,
                'target_window_end': prediction_window_end,
                'status': prediction_status,
                'description': f"Using data from minute {last_complete_candlestick['window_start']} to predict minute {prediction_window_start}" if last_complete_candlestick else "Waiting for data"
            }
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/features/status')
async def get_feature_engineering_status():
    """Get feature engineering status and configuration"""
    try:
        redis_client = get_redis_client()
        
        # Get service info
        feature_engineering = FeatureEngineering(MAGIC_KEY)
        service_id = feature_engineering.service_id
        
        # Check buffer status
        feature_buffer = FeatureBuffer(redis_client, MAGIC_KEY)
        recent_metrics = feature_buffer.get_recent_metrics()
        
        # Check candlestick status
        aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
        candlesticks = aggregator.get_historical_candlesticks(count=5)
        
        # Get last aggregation window
        last_window_key = f"{MAGIC_KEY}:last_aggregation_window"
        last_window = redis_client.get(last_window_key)
        
        redis_client.close()
        
        return JSONResponse(content={
            'enabled': ENABLE_FEATURE_ENGINEERING,
            'service_id': service_id,
            'magic_key': MAGIC_KEY,
            'configuration': {
                'window_ms': FEATURE_WINDOW_MS,
                'window_minutes': FEATURE_WINDOW_MS / 60000,
                'buffer_size': 30,
                'lag_windows': [1, 5, 10],
                'ma_periods': [5, 15, 30]
            },
            'status': {
                'buffer_metrics_count': len(recent_metrics),
                'candlesticks_count': len(candlesticks),
                'last_aggregation_window': int(last_window) if last_window else None,
                'is_collecting': len(recent_metrics) > 0
            },
            'latest_metrics': recent_metrics[-3:] if recent_metrics else [],
            'latest_candlestick': candlesticks[-1] if candlesticks else None
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.middleware("http")
async def feature_engineering_middleware(request: Request, call_next):
    """Middleware to update feature engineering pipeline after request processing"""
    
    # Check if feature engineering is enabled
    if not ENABLE_FEATURE_ENGINEERING:
        return await call_next(request)
    
    # Skip for non-API paths, monitoring, and prediction endpoints
    # These endpoints are for observability and should not affect metrics
    skip_paths = [
        # Documentation and static
        '/', '/docs', '/openapi.json', '/favicon.ico',
        
        # Feature engineering monitoring
        '/features/current', '/features/buffer', 
        '/features/candlesticks', '/features/vector',
        '/features/status', '/features/realtime',
        
        # Prediction endpoints (should not affect metrics)
        '/prediction/next_minute',
        '/predict',
        '/predict/realtime',
        '/predict/classical',
        '/predict/classical/realtime',
        '/predict/classical/naive',
        '/predict/classical/naive/realtime',
        '/observe/realtime/summary',
        
        # Actual measurement endpoints (for comparison)
        '/actual/current',
        '/actual/recent',
        
        # Model management
        '/model/info',
        '/model/reload'
    ]
    
    # Also skip dynamic paths for actual and compare endpoints
    if request.url.path in skip_paths:
        return await call_next(request)
    
    # Skip paths with parameters (e.g., /actual/1234567890, /compare/1234567890)
    if request.url.path.startswith('/actual/') or request.url.path.startswith('/compare/'):
        return await call_next(request)
    
    # Start timing
    start_time = int(time.time() * 1000)
    
    # Process the request
    response = await call_next(request)
    
    # End timing
    end_time = int(time.time() * 1000)
    processing_time = end_time - start_time
    
    # Only track successful requests and errors (skip redirects)
    if response.status_code < 300 or response.status_code >= 400:
        # Create background task for feature engineering
        background_tasks = BackgroundTasks()
        background_tasks.add_task(
            update_feature_engineering_async,
            magic_key=MAGIC_KEY,
            processing_time=processing_time,
            status_code=response.status_code,
            timestamp=end_time,
            path=str(request.url.path),
            method=request.method
        )
        
        # Add background tasks to response if it's a Response object
        if isinstance(response, Response):
            # Preserve existing background tasks if any
            if hasattr(response, 'background') and response.background:
                # Add our task to existing background tasks
                response.background.add_task(
                    update_feature_engineering_async,
                    magic_key=MAGIC_KEY,
                    processing_time=processing_time,
                    status_code=response.status_code,
                    timestamp=end_time,
                    path=str(request.url.path),
                    method=request.method
                )
            else:
                response.background = background_tasks
    
    return response


# @app.middleware("http")
# async def put_status_code_back(request: Request, call_next):
#     # Skip logging for docs and static paths early to avoid unnecessary processing
#     if request.url.path in ['/', '/docs', '/openapi.json', '/favicon.ico']:
#         return await call_next(request)
    
#     # Start timing
#     ts = int(time.time() * 1000)
    
#     # Process the request
#     response = await call_next(request)
    
#     # End timing
#     te = int(time.time() * 1000)
#     processing_time = te - ts
    
#     # Skip full body processing for streaming responses or large files
#     if response.status_code >= 400 or 'text/html' in response.headers.get('content-type', '') or 'application/json' in response.headers.get('content-type', ''):
#         # Only process response body for errors or HTML/JSON responses
#         body_chunks = []
#         async for chunk in response.body_iterator:
#             body_chunks.append(chunk)
#         response_body = b''.join(body_chunks)
#         response_body_str = response_body.decode('utf-8', errors='replace')
        
#         # Skip further processing for 404 attacks
#         if response.status_code == 404 and response_body_str == '{"detail":"Not Found"}':
#             return Response(
#                 content=response_body,
#                 status_code=response.status_code,
#                 headers=dict(response.headers),
#                 media_type=response.media_type
#             )
        
#         # Create a new response with the collected body
#         new_response = Response(
#             content=response_body,
#             status_code=response.status_code,
#             headers=dict(response.headers),
#             media_type=response.media_type
#         )
#     else:
#         # For other responses, don't collect the body - just pass through
#         response_body_str = ""
#         new_response = response
    
#     # Use background task for Redis and DB operations to avoid blocking response
#     background_tasks = BackgroundTasks()
#     background_tasks.add_task(
#         log_request_data,
#         magic_key=MAGIC_KEY,
#         pod_name=os.getenv('MY_POD_NAME', 'unknown'),
#         method=request.method,
#         path=str(request.url.path),
#         status_code=response.status_code,
#         processing_time=processing_time,
#         request_headers=dict(request.headers),
#         response_body=response_body_str
#     )
    
#     # Add background tasks to response
#     if isinstance(new_response, Response):
#         new_response.background = background_tasks
#         return new_response
#     else:
#         # For StreamingResponse or other response types, wrap it
#         return new_response

async def log_request_data(
    magic_key: str,
    pod_name: str,
    method: str,
    path: str,
    status_code: int,
    processing_time: int,
    request_headers: dict,
    response_body: str
):
    """Background task to handle Redis and database logging"""
    
    # Get pod statistics from Redis
    total_pods, pods_in_error = await update_pod_metrics(magic_key, pod_name)
    
    # Log to database
    await log_to_database(
        magic_key=magic_key,
        pod_name=pod_name,
        method=method,
        path=path,
        status_code=status_code,
        processing_time=processing_time,
        total_pods=total_pods,
        pods_in_error=pods_in_error,
        request_headers=request_headers,
        response_body=response_body
    )

async def update_feature_engineering_async(
    magic_key: str,
    processing_time: int,
    status_code: int,
    timestamp: int = None,
    path: str = None,
    method: str = None
):
    """Background task to update feature engineering pipeline
    
    Args:
        magic_key: Service identifier
        processing_time: Request processing time in ms
        status_code: HTTP response status code
        timestamp: Request timestamp in ms
        path: Request path (optional, for debugging)
        method: HTTP method (optional, for debugging)
    """
    try:
        redis_client = get_redis_client()
        
        if timestamp is None:
            timestamp = int(time.time() * 1000)
        
        # Get current pod count from Redis
        active_pods_key = f"{magic_key}:active_pods"
        total_pods = redis_client.scard(active_pods_key)
        if total_pods == 0:
            total_pods = 1  # Default to 1 if no pods registered
        
        error_pods_key = f"{magic_key}:error_pods"
        pods_in_error = redis_client.scard(error_pods_key)
        
        # Create metric entry
        metric_data = {
            'processing_time': processing_time,
            'status_code': status_code,
            'total_pods': total_pods,
            'pods_in_error': pods_in_error,
            'timestamp': timestamp
        }
        
        # Optionally add path and method for debugging
        if path:
            metric_data['path'] = path
        if method:
            metric_data['method'] = method
        
        # Add to feature buffer (uses auto-configured window size based on service)
        feature_buffer = FeatureBuffer(redis_client, magic_key)
        feature_buffer.add_metric(timestamp, metric_data)
        
        # Update candlestick aggregator with custom window
        aggregator = CandlestickAggregator(redis_client, magic_key, window_ms=FEATURE_WINDOW_MS)
        aggregator.add_request_metric(
            processing_time=processing_time,
            status_code=status_code,
            total_pods=total_pods,
            timestamp=timestamp
        )
        
        # Optional: Trigger aggregation if window has changed
        current_window = (timestamp // FEATURE_WINDOW_MS) * FEATURE_WINDOW_MS
        last_window_key = f"{magic_key}:last_aggregation_window"
        last_window = redis_client.get(last_window_key)
        
        if last_window is None or int(last_window) < current_window:
            # New window started, force aggregation of previous window
            aggregator._aggregate_and_store_window()
            redis_client.set(last_window_key, current_window)
            
            # Log aggregation event
            if path and method:
                print(f"[Feature Engineering] Window aggregated for {magic_key} at {current_window}")
        
    except Exception as e:
        print(f"[Feature Engineering Error] {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            redis_client.close()
        except:
            pass

async def update_pod_metrics(magic_key: str, pod_name: str) -> tuple[int, int]:
    """Update pod metrics in Redis and return counts"""
    try:
        redis_client = get_redis_client()
        
        # Use Redis sets for efficient pod tracking
        active_pods_key = f"{magic_key}:active_pods"
        error_pods_key = f"{magic_key}:error_pods"
        
        # Register this pod with TTL
        pod_key = f"{magic_key}:{pod_name}"
        redis_client.set(pod_key, 1, ex=60)  # 60s expiry for auto-cleanup
        
        # Add to active pods set
        redis_client.sadd(active_pods_key, pod_name)
        redis_client.expire(active_pods_key, 60)
        
        # Check pod health (you can customize this logic)
        is_pod_healthy = True  # Implement your own health check logic here
        
        # Update error set if needed
        if not is_pod_healthy:
            redis_client.sadd(error_pods_key, pod_name)
            redis_client.expire(error_pods_key, 60)
        else:
            redis_client.srem(error_pods_key, pod_name)
        
        # Get counts using efficient SCARD operation
        total_pods = redis_client.scard(active_pods_key)
        pods_in_error = redis_client.scard(error_pods_key)
        
        return total_pods, pods_in_error
    except Exception as e:
        print(f"Redis error: {e}")
        return 1, 0  # Default values on error
    finally:
        try:
            redis_client.close()
        except:
            pass

async def log_to_database(
    magic_key: str,
    pod_name: str,
    method: str,
    path: str,
    status_code: int,
    processing_time: int,
    total_pods: int,
    pods_in_error: int,
    request_headers: dict,
    response_body: str
):
    """Log request details to database"""
    db = SessionLocal()
    try:
        new_log = Log(
            magic_key=magic_key,
            pod_name=pod_name,
            method=method,
            path=path,
            status_code=status_code,
            processing_time=processing_time,
            total_pods=total_pods,
            pods_in_error=pods_in_error,
            request_headers=request_headers,
            response_body=response_body
        )
        db.add(new_log)
        db.commit()
    except Exception as e:
        print(f"Database logging error: {e}")
    finally:
        db.close()


# Prediction endpoints
@app.get('/predict')
async def predict_next_minute():
    """
    Predict the processing time for the next minute
    
    Automatically extracts features and makes prediction
    """
    try:
        if not app.state.model_predictor or not app.state.model_predictor.is_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        redis_client = get_redis_client()
        
        # Get historical candlesticks
        aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
        historical_candlesticks = aggregator.get_historical_candlesticks()
        
        if not historical_candlesticks:
            # Use bootstrap features for cold start
            feature_engineering = FeatureEngineering(MAGIC_KEY)
            features = feature_engineering._get_bootstrap_features()
            data_quality = {
                'status': 'cold_start',
                'candlesticks_available': 0,
                'quality_score': 0.0,
                'confidence': 'bootstrap'
            }
        else:
            # Extract features from last complete minute (historical only)
            feature_engineering = FeatureEngineering(MAGIC_KEY)
            features = feature_engineering.extract_features(
                [],  # do not use any real-time metrics for prediction
                historical_candlesticks
            )
            
            data_quality = feature_engineering.assess_data_quality(historical_candlesticks)
        
        redis_client.close()
        
        # Add metadata for prediction
        features['data_quality'] = data_quality
        features['service_id'] = MAGIC_KEY
        
        # Make prediction
        prediction = app.state.model_predictor.predict(features, include_confidence=True)
        
        # Add context
        current_time = int(time.time() * 1000)
        current_minute = (current_time // FEATURE_WINDOW_MS) * FEATURE_WINDOW_MS
        next_minute = current_minute + FEATURE_WINDOW_MS
        
        return JSONResponse(content={
            'service': {
                'id': MAGIC_KEY,
                'name': 'auth' if MAGIC_KEY[0] == '1' else 'user' if MAGIC_KEY[1] == '1' else 'post' if MAGIC_KEY[2] == '1' else 'comment'
            },
            'prediction': prediction,
            'time_window': {
                'current_minute': current_minute,
                'predicting_for': next_minute,
                'description': f"Predicting processing time for minute starting at {next_minute}"
            },
            'data_quality': data_quality
        })
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/observe/realtime/summary')
async def get_realtime_summary():
    """
    Aggregate predictions and actuals in a single response.

    Note:
    - ML and classical predictions use only historical (completed-minute) data.
    - Actual metrics are computed from real-time data in the current incomplete minute.
    """
    try:
        # Prepare
        redis_client = get_redis_client()

        # Time context
        now_ms = int(time.time() * 1000)
        current_window_start = (now_ms // FEATURE_WINDOW_MS) * FEATURE_WINDOW_MS

        # Historical candlesticks for features/predictions
        aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
        historical_candlesticks = aggregator.get_historical_candlesticks()

        # Recent metrics for current minute actuals
        feature_buffer = FeatureBuffer(redis_client, MAGIC_KEY)
        recent_metrics = feature_buffer.get_recent_metrics(duration_ms=FEATURE_WINDOW_MS)
        current_minute_metrics = [
            m for m in recent_metrics
            if m.get('timestamp', 0) >= current_window_start
        ]

        # Compute actuals
        if current_minute_metrics:
            processing_times = [m.get('processing_time', 0) for m in current_minute_metrics if 'processing_time' in m]
            if processing_times:
                import numpy as np
                actual_mean = float(np.mean(processing_times))
                actual_std = float(np.std(processing_times)) if len(processing_times) > 1 else 0.0
                actual_count = len(processing_times)
            else:
                actual_mean, actual_std, actual_count = 0.0, 0.0, 0
        else:
            actual_mean, actual_std, actual_count = 0.0, 0.0, 0

        # Predictions
        # ML: use existing pipeline if model loaded
        if app.state.model_predictor and app.state.model_predictor.is_loaded:
            # Reuse existing feature extraction
            feature_engineering = FeatureEngineering(MAGIC_KEY)
            if historical_candlesticks:
                features = feature_engineering.extract_features(recent_metrics=[], historical_candlesticks=historical_candlesticks)
                data_quality = feature_engineering.assess_data_quality(historical_candlesticks)
                features['data_quality'] = data_quality
                features['service_id'] = MAGIC_KEY
                ml_pred = app.state.model_predictor.predict(features, include_confidence=True)
            else:
                # cold start
                features = feature_engineering._get_bootstrap_features()
                features['data_quality'] = {'status': 'cold_start'}
                features['service_id'] = MAGIC_KEY
                ml_pred = app.state.model_predictor.predict(features, include_confidence=True)
        else:
            ml_pred = {'error': 'Model not loaded'}

        # Classical weakened, practical baseline (historical only):
        # EWMA over last 3 completed minutes + tiny trend, tightly clipped by last window range
        if historical_candlesticks:
            # Gather last up to 3 completed minutes (most recent first)
            recent = historical_candlesticks[-3:]
            m_vals = [float(c.get('processing_time_mean', 0)) for c in recent]
            # Weights emphasizing last minute heavily to keep it weak and sluggish
            base_weights = [0.85, 0.15, 0.0]
            # Normalize weights to available count
            w = base_weights[:len(m_vals)]
            s = sum(w) if sum(w) > 0 else 1.0
            w = [wi / s for wi in w]
            base = sum(wi * mi for wi, mi in zip(w, reversed(m_vals))) if len(m_vals) == 3 else \
                   sum(wi * mi for wi, mi in zip(w, m_vals[::-1]))

            # Gentle trend using last two means (if available), then clip to +/-5% of base
            if len(m_vals) >= 2:
                m0 = m_vals[-1]
                m1 = m_vals[-2]
                raw_trend = 0.10 * (m0 - m1)
            else:
                raw_trend = 0.0
            max_trend = 0.05 * base
            trend = max(-max_trend, min(max_trend, raw_trend))

            # Bounds from last window range with tight padding
            last_cs = historical_candlesticks[-1]
            high0 = float(last_cs.get('processing_time_high', last_cs.get('processing_time_max', last_cs.get('processing_time_mean', 0))))
            low0 = float(last_cs.get('processing_time_low', last_cs.get('processing_time_min', last_cs.get('processing_time_mean', 0))))
            std0 = float(last_cs.get('processing_time_std', 0))
            lower = max(0.0, low0 - 0.25 * std0)
            upper = high0 + 0.25 * std0

            weakened_value = base + trend
            if weakened_value < lower:
                weakened_value = lower
            elif weakened_value > upper:
                weakened_value = upper

            classical_naive = {
                'prediction': weakened_value,
                'method': 'ewma3+trend_clipped',
                'components': {
                    'ewma_base': base,
                    'trend': trend,
                    'lower_bound': lower,
                    'upper_bound': upper
                }
            }
        else:
            classical_naive = {'error': 'No historical data'}

        redis_client.close()

        return JSONResponse(content={
            'service': {
                'id': MAGIC_KEY,
                'name': 'auth' if MAGIC_KEY[0] == '1' else 'user' if MAGIC_KEY[1] == '1' else 'post' if MAGIC_KEY[2] == '1' else 'comment'
            },
            'timestamps': {
                'now_ms': now_ms,
                'current_minute_start': current_window_start
            },
            'ml': ml_pred,
            'classical_naive': classical_naive,
            'actual': {
                'mean': actual_mean,
                'std': actual_std,
                'count': actual_count
            }
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get('/predict/realtime')
async def predict_current_minute():
    """
    Predict the processing time for the remainder of the current minute
    
    Uses incomplete current minute data combined with historical data
    """
    try:
        if not app.state.model_predictor or not app.state.model_predictor.is_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        redis_client = get_redis_client()
        
        # Get recent metrics and historical candlesticks
        feature_buffer = FeatureBuffer(redis_client, MAGIC_KEY)
        recent_metrics = feature_buffer.get_recent_metrics(duration_ms=FEATURE_WINDOW_MS)
        
        aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
        historical_candlesticks = aggregator.get_historical_candlesticks()
        
        feature_engineering = FeatureEngineering(MAGIC_KEY)
        
        if not historical_candlesticks:
            # Use bootstrap for cold start
            features = feature_engineering._get_bootstrap_features()
            data_quality = {
                'status': 'cold_start',
                'mode': 'bootstrap',
                'quality_score': 0.0
            }
        else:
            # Extract features for current incomplete minute
            features = feature_engineering.extract_features_for_current_minute(
                recent_metrics,
                historical_candlesticks
            )
            
            # Include current minute metrics
            current_time = int(time.time() * 1000)
            current_window_start = (current_time // FEATURE_WINDOW_MS) * FEATURE_WINDOW_MS
            current_minute_metrics = [
                m for m in recent_metrics 
                if m.get('timestamp', 0) >= current_window_start
            ]
            
            data_quality = feature_engineering.assess_data_quality(historical_candlesticks)
            data_quality['current_minute_metrics'] = len(current_minute_metrics)
        
        redis_client.close()
        
        # Add metadata
        features['data_quality'] = data_quality
        features['service_id'] = MAGIC_KEY
        
        # Make prediction
        prediction = app.state.model_predictor.predict(features, include_confidence=True)
        
        # Add realtime context
        current_time = int(time.time() * 1000)
        current_minute_start = (current_time // FEATURE_WINDOW_MS) * FEATURE_WINDOW_MS
        elapsed_in_minute = current_time - current_minute_start
        remaining_in_minute = FEATURE_WINDOW_MS - elapsed_in_minute
        
        return JSONResponse(content={
            'service': {
                'id': MAGIC_KEY,
                'name': 'auth' if MAGIC_KEY[0] == '1' else 'user' if MAGIC_KEY[1] == '1' else 'post' if MAGIC_KEY[2] == '1' else 'comment'
            },
            'prediction': prediction,
            'time_context': {
                'current_minute_start': current_minute_start,
                'elapsed_ms': elapsed_in_minute,
                'remaining_ms': remaining_in_minute,
                'description': f"Predicting for remaining {remaining_in_minute}ms of current minute"
            },
            'data_quality': data_quality
        })
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/predict/classical')
async def predict_next_minute_classical():
    """
    Predict the processing time for the next minute using classical statistical methods
    
    Uses weighted moving average, trend analysis, and variance-based confidence intervals
    instead of machine learning.
    """
    try:
        redis_client = get_redis_client()
        
        # Get historical candlesticks
        aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
        historical_candlesticks = aggregator.get_historical_candlesticks()
        
        redis_client.close()
        
        # Make classical prediction
        prediction = app.state.classical_predictor.predict(historical_candlesticks)
        
        # Add context
        current_time = int(time.time() * 1000)
        current_minute = (current_time // FEATURE_WINDOW_MS) * FEATURE_WINDOW_MS
        next_minute = current_minute + FEATURE_WINDOW_MS
        
        return JSONResponse(content={
            'service': {
                'id': MAGIC_KEY,
                'name': 'auth' if MAGIC_KEY[0] == '1' else 'user' if MAGIC_KEY[1] == '1' else 'post' if MAGIC_KEY[2] == '1' else 'comment'
            },
            'prediction': prediction,
            'time_window': {
                'current_minute': current_minute,
                'predicting_for': next_minute,
                'description': f"Predicting processing time for minute starting at {next_minute}"
            },
            'comparison_note': 'This is a classical statistical prediction. Compare with /predict for ML prediction.'
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/predict/classical/realtime')
async def predict_current_minute_classical():
    """
    Predict the processing time for the remainder of the current minute using classical methods
    
    Uses weighted moving average with current minute adjustment
    """
    try:
        redis_client = get_redis_client()
        
        # Get recent metrics and historical candlesticks
        feature_buffer = FeatureBuffer(redis_client, MAGIC_KEY)
        recent_metrics = feature_buffer.get_recent_metrics(duration_ms=FEATURE_WINDOW_MS)
        
        aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
        historical_candlesticks = aggregator.get_historical_candlesticks()
        
        # Filter for current minute
        current_time = int(time.time() * 1000)
        current_window_start = (current_time // FEATURE_WINDOW_MS) * FEATURE_WINDOW_MS
        current_minute_metrics = [
            m for m in recent_metrics 
            if m.get('timestamp', 0) >= current_window_start
        ]
        
        redis_client.close()
        
        # Make classical prediction with current minute data
        prediction = app.state.classical_predictor.predict(
            historical_candlesticks, 
            current_minute_metrics
        )
        
        # Add realtime context
        elapsed_in_minute = current_time - current_window_start
        remaining_in_minute = FEATURE_WINDOW_MS - elapsed_in_minute
        
        return JSONResponse(content={
            'service': {
                'id': MAGIC_KEY,
                'name': 'auth' if MAGIC_KEY[0] == '1' else 'user' if MAGIC_KEY[1] == '1' else 'post' if MAGIC_KEY[2] == '1' else 'comment'
            },
            'prediction': prediction,
            'time_context': {
                'current_minute_start': current_window_start,
                'elapsed_ms': elapsed_in_minute,
                'remaining_ms': remaining_in_minute,
                'current_minute_requests': len(current_minute_metrics),
                'description': f"Predicting for remaining {remaining_in_minute}ms of current minute"
            },
            'comparison_note': 'This is a classical statistical prediction. Compare with /predict/realtime for ML prediction.'
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/predict/classical/naive')
async def predict_next_minute_classical_naive():
    """
    Weaker classical predictor: persistence baseline (last minute mean)
    """
    try:
        redis_client = get_redis_client()
        
        aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
        historical_candlesticks = aggregator.get_historical_candlesticks()
        
        redis_client.close()
        
        prediction = app.state.naive_classical_predictor.predict(historical_candlesticks)
        
        current_time = int(time.time() * 1000)
        current_minute = (current_time // FEATURE_WINDOW_MS) * FEATURE_WINDOW_MS
        next_minute = current_minute + FEATURE_WINDOW_MS
        
        return JSONResponse(content={
            'service': {
                'id': MAGIC_KEY,
                'name': 'auth' if MAGIC_KEY[0] == '1' else 'user' if MAGIC_KEY[1] == '1' else 'post' if MAGIC_KEY[2] == '1' else 'comment'
            },
            'prediction': prediction,
            'time_window': {
                'current_minute': current_minute,
                'predicting_for': next_minute,
                'description': f"Predicting processing time for minute starting at {next_minute}"
            },
            'comparison_note': 'Naive baseline for comparison with /predict (ML) and /predict/classical'
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/predict/classical/naive/realtime')
async def predict_current_minute_classical_naive():
    """
    Weaker classical predictor for the remainder of the current minute: mean so far
    """
    try:
        redis_client = get_redis_client()
        
        feature_buffer = FeatureBuffer(redis_client, MAGIC_KEY)
        recent_metrics = feature_buffer.get_recent_metrics(duration_ms=FEATURE_WINDOW_MS)
        
        aggregator = CandlestickAggregator(redis_client, MAGIC_KEY, window_ms=FEATURE_WINDOW_MS)
        historical_candlesticks = aggregator.get_historical_candlesticks()
        
        # Filter for current minute
        current_time = int(time.time() * 1000)
        current_window_start = (current_time // FEATURE_WINDOW_MS) * FEATURE_WINDOW_MS
        current_minute_metrics = [
            m for m in recent_metrics 
            if m.get('timestamp', 0) >= current_window_start
        ]
        
        redis_client.close()
        
        prediction = app.state.naive_classical_predictor.predict(
            historical_candlesticks,
            current_minute_metrics
        )
        
        elapsed_in_minute = current_time - current_window_start
        remaining_in_minute = FEATURE_WINDOW_MS - elapsed_in_minute
        
        return JSONResponse(content={
            'service': {
                'id': MAGIC_KEY,
                'name': 'auth' if MAGIC_KEY[0] == '1' else 'user' if MAGIC_KEY[1] == '1' else 'post' if MAGIC_KEY[2] == '1' else 'comment'
            },
            'prediction': prediction,
            'time_context': {
                'current_minute_start': current_window_start,
                'elapsed_ms': elapsed_in_minute,
                'remaining_ms': remaining_in_minute,
                'current_minute_requests': len(current_minute_metrics),
                'description': f"Predicting for remaining {remaining_in_minute}ms of current minute"
            },
            'comparison_note': 'Naive baseline for comparison with /predict/realtime (ML) and /predict/classical/realtime'
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/actual/current')
async def get_current_actual_metrics():
    """
    Get the actual measured metrics for the current incomplete minute
    
    Returns:
        Real-time metrics for the current minute (updates continuously)
    """
    try:
        redis_client = get_redis_client()
        
        # Get current minute boundaries FIRST
        current_time = int(time.time() * 1000)
        current_window_start = (current_time // FEATURE_WINDOW_MS) * FEATURE_WINDOW_MS
        elapsed_in_minute = current_time - current_window_start
        
        # Get metrics from the START of current minute (not sliding window)
        feature_buffer = FeatureBuffer(redis_client, MAGIC_KEY)
        # Get up to 70 seconds to ensure we capture the full minute even with clock drift
        recent_metrics = feature_buffer.get_recent_metrics(duration_ms=elapsed_in_minute + 10000)
        
        # Filter for current minute only (fixed window)
        current_minute_metrics = [
            m for m in recent_metrics 
            if current_window_start <= m.get('timestamp', 0) < current_window_start + FEATURE_WINDOW_MS
        ]
        
        # Calculate actual metrics if we have data
        if current_minute_metrics:
            processing_times = [m['processing_time'] for m in current_minute_metrics if 'processing_time' in m]
            status_codes = [m.get('status_code', 200) for m in current_minute_metrics]
            
            if processing_times:
                import numpy as np
                actual_metrics = {
                    'processing_time_mean': float(np.mean(processing_times)),
                    'processing_time_median': float(np.median(processing_times)),
                    'processing_time_std': float(np.std(processing_times)) if len(processing_times) > 1 else 0,
                    'processing_time_p95': float(np.percentile(processing_times, 95)) if len(processing_times) > 1 else processing_times[0],
                    'processing_time_p99': float(np.percentile(processing_times, 99)) if len(processing_times) > 1 else processing_times[0],
                    'processing_time_min': float(min(processing_times)),
                    'processing_time_max': float(max(processing_times)),
                    'request_count': len(current_minute_metrics),
                    'success_rate': sum(1 for s in status_codes if 200 <= s < 300) / len(status_codes) if status_codes else 0,
                    'client_error_rate': sum(1 for s in status_codes if 400 <= s < 500) / len(status_codes) if status_codes else 0,
                    'server_error_rate': sum(1 for s in status_codes if 500 <= s < 600) / len(status_codes) if status_codes else 0
                }
            else:
                actual_metrics = {
                    'processing_time_mean': 0,
                    'processing_time_median': 0,
                    'processing_time_std': 0,
                    'processing_time_p95': 0,
                    'processing_time_p99': 0,
                    'processing_time_min': 0,
                    'processing_time_max': 0,
                    'request_count': 0,
                    'success_rate': 0,
                    'client_error_rate': 0,
                    'server_error_rate': 0
                }
        else:
            actual_metrics = {
                'processing_time_mean': 0,
                'processing_time_median': 0,
                'processing_time_std': 0,
                'processing_time_p95': 0,
                'processing_time_p99': 0,
                'processing_time_min': 0,
                'processing_time_max': 0,
                'request_count': 0,
                'success_rate': 0,
                'client_error_rate': 0,
                'server_error_rate': 0
            }
        
        redis_client.close()
        
        # elapsed_in_minute already calculated above
        
        return JSONResponse(content={
            'service': {
                'id': MAGIC_KEY,
                'name': 'auth' if MAGIC_KEY[0] == '1' else 'user' if MAGIC_KEY[1] == '1' else 'post' if MAGIC_KEY[2] == '1' else 'comment'
            },
            'window': {
                'start': current_window_start,
                'end': current_window_start + FEATURE_WINDOW_MS,
                'elapsed_ms': elapsed_in_minute,
                'remaining_ms': FEATURE_WINDOW_MS - elapsed_in_minute,
                'timestamp_human': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(current_window_start/1000)),
                'is_complete': False
            },
            'actual_metrics': actual_metrics,
            'data_points': len(current_minute_metrics)
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if MAGIC_KEY[0] == "1":
    app.include_router(routers.auth_router)

if MAGIC_KEY[1] == "1":
    app.include_router(routers.user_router, dependencies=[Depends(simulated_error)])

if MAGIC_KEY[2] == "1":
    app.include_router(routers.post_router, dependencies=[Depends(simulated_error)])

if MAGIC_KEY[3] == "1":
    app.include_router(routers.comment_router, dependencies=[Depends(simulated_error)])
