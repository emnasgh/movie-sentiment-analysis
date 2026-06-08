"""
URL Configuration for predictor app
"""
from django.urls import path
from . import views

urlpatterns = [
    # Homepage
    path('', views.home, name='home'),
    
    # Prediction endpoints
    path('predict/', views.predict_sentiment, name='predict'),
    path('predict-batch/', views.predict_batch, name='predict-batch'),
    
    # Information endpoints
    path('info/', views.model_info, name='model-info'),
    path('health/', views.health_check, name='health'),
    path('versions/', views.list_versions, name='list-versions'),
    
    # A/B Testing
    path('ab-stats/', views.ab_test_stats, name='ab-stats'),
]