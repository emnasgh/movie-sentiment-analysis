"""
Main URL Configuration for sentiment_api
"""
from django.contrib import admin
from django.urls import path, include

urlpatterns = [
    path('admin/', admin.site.urls),
    path('api/', include('predictor.urls')),  # API endpoints
    path('', include('predictor.urls')),       # Homepage
]