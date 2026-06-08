"""
API Views for Movie Sentiment Analysis
Handles prediction requests with A/B testing and model versioning
"""
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
from django.shortcuts import render
from django.conf import settings
from .model_loader import ModelVersionManager
from .ab_testing import ab_manager
import time

# ============================================
# HOMEPAGE VIEW
# ============================================
def home(request):
    """Render the web interface homepage"""
    context = {
        'model_versions': settings.MODEL_VERSIONS,
        'default_version': settings.DEFAULT_MODEL_VERSION,
        'ab_testing_enabled': settings.AB_TESTING_ENABLED
    }
    return render(request, 'index.html', context)


# ============================================
# SINGLE PREDICTION ENDPOINT
# ============================================
@api_view(['POST'])
def predict_sentiment(request):
    """
    Predict sentiment for a single movie review
    
    POST /api/predict/
    Request Body:
    {
        "review": "This movie was amazing!",
        "user_id": "user123" (optional),
        "version": "v1.0" (optional - force specific version)
    }
    
    Response:
    {
        "sentiment": "positive",
        "emoji": "😊",
        "confidence": 95.2,
        "probabilities": {"negative": 4.8, "positive": 95.2},
        "model_version": "v1.0",
        "model_info": {...},
        "inference_time_ms": 45.2,
        "ab_test_info": {...}
    }
    """
    try:
        # Get request data
        review_text = request.data.get('review', '')
        user_id = request.data.get('user_id', None)
        force_version = request.data.get('version', None)
        
        # Validation
        if not review_text:
            return Response(
                {"error": "No review text provided"},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        if len(review_text) < 10:
            return Response(
                {"error": "Review too short (minimum 10 characters)"},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # ============================================
        # A/B TESTING: SELECT MODEL VERSION
        # ============================================
        selected_version = ab_manager.select_variant(
            user_id=user_id,
            force_version=force_version
        )
        
        print(f"\n🧪 A/B Test: User '{user_id or 'anonymous'}' → Model {selected_version}")
        
        # ============================================
        # LOAD MODEL AND MAKE PREDICTION
        # ============================================
        model = ModelVersionManager(version=selected_version)
        
        start_time = time.time()
        result = model.predict(review_text)
        total_time = (time.time() - start_time) * 1000
        
        # ============================================
        # LOG A/B TEST RESULT
        # ============================================
        ab_manager.log_result(
            variant=selected_version,
            user_id=user_id,
            prediction=result['sentiment'],
            confidence=result['confidence'],
            inference_time=result['inference_time_ms'],
            review_text=review_text
        )
        
        # ============================================
        # ADD METADATA TO RESPONSE
        # ============================================
        result['review'] = review_text
        result['review_length'] = len(review_text)
        result['word_count'] = len(review_text.split())
        result['total_processing_time_ms'] = round(total_time, 2)
        
        # A/B testing info
        result['ab_test_info'] = {
            "enabled": settings.AB_TESTING_ENABLED,
            "strategy": settings.AB_TESTING_STRATEGY,
            "selected_version": selected_version,
            "user_requested_version": force_version is not None
        }
        
        return Response(result, status=status.HTTP_200_OK)
    
    except ValueError as e:
        return Response(
            {"error": f"Invalid model version: {str(e)}"},
            status=status.HTTP_400_BAD_REQUEST
        )
    
    except Exception as e:
        return Response(
            {"error": f"Prediction failed: {str(e)}"},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


# ============================================
# BATCH PREDICTION ENDPOINT
# ============================================
@api_view(['POST'])
def predict_batch(request):
    """
    Predict sentiment for multiple reviews (batch processing)
    
    POST /api/predict-batch/
    Request Body:
    {
        "reviews": ["Great movie!", "Terrible film"],
        "version": "v1.0" (optional),
        "batch_size": 16 (optional)
    }
    
    Response:
    {
        "results": [...],
        "total_reviews": 2,
        "processed_reviews": 2,
        "total_time_ms": 150.5,
        "avg_time_per_review_ms": 75.25,
        "model_version": "v1.0",
        "batch_size": 16
    }
    """
    try:
        reviews = request.data.get('reviews', [])
        version = request.data.get('version', settings.DEFAULT_MODEL_VERSION)
        batch_size = request.data.get('batch_size', 16)
        
        # Validation
        if not reviews:
            return Response(
                {"error": "No reviews provided"},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        if not isinstance(reviews, list):
            return Response(
                {"error": "Reviews must be a list"},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        if len(reviews) > 100:
            return Response(
                {"error": "Maximum 100 reviews per batch (inference scaling limit)"},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Validate version
        if version not in settings.MODEL_VERSIONS:
            return Response(
                {"error": f"Invalid model version. Available: {list(settings.MODEL_VERSIONS.keys())}"},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # ============================================
        # LOAD MODEL AND BATCH PREDICT
        # ============================================
        model = ModelVersionManager(version=version)
        
        start_time = time.time()
        
        # Filter out reviews that are too short
        valid_reviews = [r for r in reviews if len(r) >= 10]
        skipped_count = len(reviews) - len(valid_reviews)
        
        # Batch prediction
        results = model.batch_predict(
            texts=valid_reviews,
            batch_size=batch_size
        )
        
        total_time = (time.time() - start_time) * 1000
        
        # ============================================
        # PREPARE RESPONSE
        # ============================================
        response_data = {
            "results": results,
            "total_reviews": len(reviews),
            "processed_reviews": len(results),
            "skipped_reviews": skipped_count,
            "total_time_ms": round(total_time, 2),
            "avg_time_per_review_ms": round(total_time / len(results), 2) if results else 0,
            "model_version": version,
            "model_info": settings.MODEL_VERSIONS[version],
            "batch_size": batch_size,
            "optimization": "Batched inference for improved throughput"
        }
        
        return Response(response_data, status=status.HTTP_200_OK)
    
    except Exception as e:
        return Response(
            {"error": f"Batch prediction failed: {str(e)}"},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


# ============================================
# MODEL INFORMATION ENDPOINT
# ============================================
@api_view(['GET'])
def model_info(request):
    """
    Get comprehensive information about available models
    
    GET /api/info/
    
    Response includes:
    - Available model versions
    - Model configurations
    - A/B testing setup
    - API endpoints
    - Performance metrics
    """
    available_versions = ModelVersionManager.get_available_versions()
    
    return Response({
        "service_name": "Movie Sentiment Analysis API",
        "framework": "PyTorch + Hugging Face Transformers",
        "serving_framework": "Django REST Framework",
        "model_architecture": "DistilBERT (66M parameters)",
        "task": "Binary Sentiment Classification (Positive/Negative)",
        "training_data": "IMDB Movie Reviews Dataset",
        
        # Model versions
        "default_version": settings.DEFAULT_MODEL_VERSION,
        "available_versions": available_versions,
        "model_details": {
            version: {
                "description": config['description'],
                "layers": config['layers'],
                "hidden_size": config['hidden_size'],
                "epochs_trained": config['epochs'],
                "accuracy": f"{config['accuracy']*100:.1f}%",
                "avg_inference_time": f"{config['inference_time_ms']}ms",
                "use_case": config['use_case']
            }
            for version, config in settings.MODEL_VERSIONS.items()
        },
        
        # A/B Testing
        "ab_testing": {
            "enabled": settings.AB_TESTING_ENABLED,
            "strategy": settings.AB_TESTING_STRATEGY,
            "traffic_split": settings.AB_TRAFFIC_SPLIT,
            "description": "Automatically routes requests to different model versions for comparison"
        },
        
        # Inference optimization
        "optimizations": {
            "batching": "Support for batch predictions (up to 100 reviews)",
            "model_caching": "Models loaded once and cached in memory",
            "cold_start_mitigation": "Default model pre-loaded at server startup",
            "inference_scaling": "Configurable batch sizes for throughput optimization"
        },
        
        # API endpoints
        "endpoints": {
            "predict": {
                "url": "/api/predict/",
                "method": "POST",
                "description": "Single review sentiment prediction with A/B testing"
            },
            "batch": {
                "url": "/api/predict-batch/",
                "method": "POST",
                "description": "Batch prediction for multiple reviews"
            },
            "info": {
                "url": "/api/info/",
                "method": "GET",
                "description": "Model and service information"
            },
            "health": {
                "url": "/api/health/",
                "method": "GET",
                "description": "Service health check"
            },
            "ab_stats": {
                "url": "/api/ab-stats/",
                "method": "GET",
                "description": "A/B testing experiment statistics"
            },
            "versions": {
                "url": "/api/versions/",
                "method": "GET",
                "description": "List all available model versions"
            }
        },
        
        # Technical stack
        "technology_stack": {
            "ml_framework": "PyTorch 2.1.1",
            "transformers": "Hugging Face Transformers 4.35.2",
            "serving": "Django 4.2.7 + DRF 3.14.0",
            "model_versioning": "Custom implementation with multi-version support",
            "ab_testing": "Custom A/B testing framework",
            "inference_optimization": "Batching, caching, pre-loading"
        }
    })


# ============================================
# HEALTH CHECK ENDPOINT
# ============================================
@api_view(['GET'])
def health_check(request):
    """
    Health check endpoint for monitoring
    
    GET /api/health/
    
    Checks:
    - Service is running
    - Models are loaded
    - Basic functionality works
    """
    try:
        # Try to load default model
        default_model = ModelVersionManager(version=settings.DEFAULT_MODEL_VERSION)
        
        # Quick prediction test
        test_result = default_model.predict("This is a test")
        
        return Response({
            "status": "healthy",
            "service": "Movie Sentiment Analysis API",
            "default_model": settings.DEFAULT_MODEL_VERSION,
            "default_model_loaded": True,
            "test_prediction": test_result['sentiment'],
            "ab_testing_enabled": settings.AB_TESTING_ENABLED,
            "available_versions": list(settings.MODEL_VERSIONS.keys())
        })
    
    except Exception as e:
        return Response({
            "status": "unhealthy",
            "error": str(e)
        }, status=status.HTTP_503_SERVICE_UNAVAILABLE)


# ============================================
# A/B TESTING STATISTICS ENDPOINT
# ============================================
@api_view(['GET'])
def ab_test_stats(request):
    """
    Get A/B testing experiment statistics
    
    GET /api/ab-stats/
    
    Returns metrics for each model version:
    - Request counts
    - Average confidence
    - Average inference time
    - Expected accuracy
    """
    stats = ab_manager.get_experiment_stats()
    
    return Response({
        "experiment_info": {
            "name": "Model Version Comparison",
            "enabled": settings.AB_TESTING_ENABLED,
            "strategy": settings.AB_TESTING_STRATEGY,
            "traffic_split": settings.AB_TRAFFIC_SPLIT
        },
        "statistics": stats,
        "model_versions": {
            version: {
                "description": config['description'],
                "expected_accuracy": f"{config['accuracy']*100:.1f}%",
                "use_case": config['use_case']
            }
            for version, config in settings.MODEL_VERSIONS.items()
        }
    })


# ============================================
# LIST MODEL VERSIONS ENDPOINT
# ============================================
@api_view(['GET'])
def list_versions(request):
    """
    List all available model versions with details
    
    GET /api/versions/
    """
    versions_info = ModelVersionManager.get_available_versions()
    
    return Response({
        "total_versions": len(versions_info),
        "default_version": settings.DEFAULT_MODEL_VERSION,
        "versions": versions_info,
        "comparison": {
            "fastest": "v1.1 (40ms)",
            "most_accurate": "v2.0 (89%)",
            "balanced": "v1.0 (86%, 80ms)"
        }
    })