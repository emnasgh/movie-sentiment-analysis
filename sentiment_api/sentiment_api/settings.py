"""
Django settings for sentiment_api project.
"""

from pathlib import Path

# Build paths inside the project like this: BASE_DIR / 'subdir'.
BASE_DIR = Path(__file__).resolve().parent.parent

# SECURITY WARNING: keep the secret key used in production secret!
SECRET_KEY = 'django-insecure-_p!5x5b(a&(svs_h8^_md4kwv^albwmk(u4&b!*@6h7s6#yg@*'

# SECURITY WARNING: don't run with debug turned on in production!
DEBUG = True

ALLOWED_HOSTS = []

# Application definition
INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'rest_framework',  # ← ADDED
    'predictor',       # ← ADDED
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'sentiment_api.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',  # ← ADDED
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'sentiment_api.wsgi.application'

# Database
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}

# Password validation
AUTH_PASSWORD_VALIDATORS = [
    {
        'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator',
    },
]

# Internationalization
LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_I18N = True
USE_TZ = True

# Static files (CSS, JavaScript, Images)
STATIC_URL = 'static/'

# Default primary key field type
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# ============================================
# REST FRAMEWORK CONFIGURATION
# ============================================
REST_FRAMEWORK = {
    'DEFAULT_RENDERER_CLASSES': [
        'rest_framework.renderers.JSONRenderer',
        'rest_framework.renderers.BrowsableAPIRenderer',
    ],
    'DEFAULT_PARSER_CLASSES': [
        'rest_framework.parsers.JSONParser',
    ]
}

# ============================================
# MODEL PATHS CONFIGURATION
# ============================================
# Path to your trained models (relative to Django project root)
import os
MODELS_BASE_DIR = os.path.join(BASE_DIR.parent, 'models')

# Model versions configuration
MODEL_VERSIONS = {
    'v1.0': {
        'path': os.path.join(MODELS_BASE_DIR, 'v1.0'),
        'description': 'Balanced model - 2 layers, 5 epochs, 86% accuracy',
        'layers': 2,
        'hidden_size': 256,
        'epochs': 5,
        'accuracy': 0.86,
        'inference_time_ms': 80,
        'use_case': 'Balanced performance'
    },
    'v1.1': {
        'path': os.path.join(MODELS_BASE_DIR, 'v1.1'),
        'description': 'Fast model - 1 layer, 3 epochs, 83% accuracy',
        'layers': 1,
        'hidden_size': 128,
        'epochs': 3,
        'accuracy': 0.83,
        'inference_time_ms': 40,
        'use_case': 'Speed optimized'
    },
    'v2.0': {
        'path': os.path.join(MODELS_BASE_DIR, 'v2.0'),
        'description': 'High accuracy model - 2 layers, 8 epochs, 89% accuracy',
        'layers': 2,
        'hidden_size': 256,
        'epochs': 8,
        'accuracy': 0.89,
        'inference_time_ms': 85,
        'use_case': 'Accuracy optimized'
    }
}

# Default model version for API
DEFAULT_MODEL_VERSION = 'v1.0'

# A/B Testing Configuration
AB_TESTING_ENABLED = True
AB_TESTING_STRATEGY = 'random'  # Options: 'random', 'user_based', 'performance_based'

# Traffic split for A/B testing (percentages must sum to 100)
AB_TRAFFIC_SPLIT = {
    'v1.0': 34,  # 34% traffic
    'v1.1': 33,  # 33% traffic
    'v2.0': 33,  # 33% traffic
}