"""
Model Loader for Custom LSTM Sentiment Analysis
Handles loading and caching of different LSTM model versions
"""
import os
import torch
import torch.nn as nn
import pickle
import re
from django.conf import settings
import time


# ============================================
# LSTM MODEL ARCHITECTURE (SAME AS TRAINING)
# ============================================
class SentimentLSTM(nn.Module):
    """LSTM-based sentiment classifier"""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout):
        super(SentimentLSTM, self).__init__()
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # LSTM layer
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected output layer
        self.fc = nn.Linear(hidden_dim, 1)
        
        # Sigmoid activation for binary classification
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x shape: (batch_size, seq_len)
        
        # Embedding: (batch_size, seq_len, embedding_dim)
        embedded = self.embedding(x)
        
        # LSTM: output shape (batch_size, seq_len, hidden_dim)
        lstm_out, (hidden, cell) = self.lstm(embedded)
        
        # Use the last hidden state
        last_hidden = hidden[-1]
        
        # Dropout
        dropped = self.dropout(last_hidden)
        
        # Fully connected
        output = self.fc(dropped)
        
        # Sigmoid activation
        output = self.sigmoid(output)
        
        return output.squeeze()


# ============================================
# TEXT PREPROCESSING (SAME AS TRAINING)
# ============================================
def clean_text(text):
    """Clean and normalize text"""
    text = str(text).lower()
    text = re.sub(r'<br\s*/?>|<.*?>', ' ', text)  # Remove HTML tags
    text = re.sub(r'[^a-z\s]', '', text)  # Keep only letters and spaces
    text = re.sub(r'\s+', ' ', text).strip()  # Remove extra spaces
    return text


def text_to_sequence(text, word2idx, max_len):
    """Convert text to sequence of word indices"""
    words = clean_text(text).split()
    sequence = [word2idx.get(word, word2idx['<UNK>']) for word in words]
    
    # Pad or truncate to max_len
    if len(sequence) < max_len:
        sequence = sequence + [word2idx['<PAD>']] * (max_len - len(sequence))
    else:
        sequence = sequence[:max_len]
    
    return sequence


# ============================================
# MODEL VERSION MANAGER
# ============================================
class ModelVersionManager:
    """
    Manages multiple versions of LSTM sentiment analysis models
    Implements caching for memory efficiency
    """
    _instances = {}  # Cache for loaded models
    
    def __init__(self, version=None):
        if version is None:
            version = settings.DEFAULT_MODEL_VERSION
        
        if version not in settings.MODEL_VERSIONS:
            raise ValueError(
                f"Invalid model version: {version}. "
                f"Available: {list(settings.MODEL_VERSIONS.keys())}"
            )
        
        self.version = version
        self.config = settings.MODEL_VERSIONS[version]
        
        # Load model if not already loaded
        if version not in ModelVersionManager._instances:
            self._load_model()
            ModelVersionManager._instances[version] = {
                'model': self.model,
                'vocabulary': self.vocabulary,
                'model_info': self.model_info
            }
        else:
            # Use cached model
            cached = ModelVersionManager._instances[version]
            self.model = cached['model']
            self.vocabulary = cached['vocabulary']
            self.model_info = cached['model_info']
    
    def _load_model(self):
        """Load LSTM model, vocabulary, and config from disk"""
        model_path = self.config['path']
        
        print(f"\n{'='*70}")
        print(f"🔄 Loading LSTM Model Version: {self.version}")
        print(f"{'='*70}")
        print(f"📁 Path: {model_path}")
        print(f"📊 Config: {self.config['description']}")
        
        start_time = time.time()
        
        try:
            # Check if model directory exists
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model directory not found: {model_path}")
            
            # ============================================
            # STEP 1: Load vocabulary
            # ============================================
            vocab_path = os.path.join(model_path, 'vocabulary.pkl')
            if not os.path.exists(vocab_path):
                raise FileNotFoundError(f"Vocabulary not found: {vocab_path}")
            
            with open(vocab_path, 'rb') as f:
                self.vocabulary = pickle.load(f)
            
            print(f"✅ Vocabulary loaded: {len(self.vocabulary):,} words")
            
            # ============================================
            # STEP 2: Load model info
            # ============================================
            info_path = os.path.join(model_path, 'model_info.pkl')
            if not os.path.exists(info_path):
                raise FileNotFoundError(f"Model info not found: {info_path}")
            
            with open(info_path, 'rb') as f:
                self.model_info = pickle.load(f)
            
            print(f"✅ Model info loaded")
            print(f"   - Vocab size: {self.model_info['vocab_size']:,}")
            print(f"   - Embedding dim: {self.model_info['embedding_dim']}")
            print(f"   - Hidden dim: {self.model_info['hidden_dim']}")
            print(f"   - Layers: {self.model_info['num_layers']}")
            print(f"   - Test accuracy: {self.model_info['test_accuracy']*100:.2f}%")
            
            # ============================================
            # STEP 3: Initialize model architecture
            # ============================================
            self.model = SentimentLSTM(
                vocab_size=self.model_info['vocab_size'],
                embedding_dim=self.model_info['embedding_dim'],
                hidden_dim=self.model_info['hidden_dim'],
                num_layers=self.model_info['num_layers'],
                dropout=self.model_info['dropout']
            )
            
            # ============================================
            # STEP 4: Load trained weights
            # ============================================
            weights_path = os.path.join(model_path, 'best_model.pth')
            if not os.path.exists(weights_path):
                raise FileNotFoundError(f"Model weights not found: {weights_path}")
            
            self.model.load_state_dict(
                torch.load(weights_path, map_location=torch.device('cpu'))
            )
            self.model.eval()  # Set to evaluation mode
            
            print(f"✅ Model weights loaded")
            
            load_time = time.time() - start_time
            
            print(f"✅ Model loaded successfully in {load_time:.2f}s")
            print(f"📈 Expected accuracy: {self.config['accuracy']*100:.1f}%")
            print(f"⚡ Expected inference time: ~{self.config['inference_time_ms']}ms")
            print(f"{'='*70}\n")
            
        except Exception as e:
            print(f"❌ Error loading model {self.version}: {e}")
            print(f"\nTroubleshooting:")
            print(f"1. Check if model exists at: {model_path}")
            print(f"2. Required files:")
            print(f"   - best_model.pth (model weights)")
            print(f"   - vocabulary.pkl (word vocabulary)")
            print(f"   - model_info.pkl (model configuration)")
            print(f"3. Check file permissions")
            raise
    
    def predict(self, text):
        """
        Predict sentiment for given text
        
        Args:
            text (str): Input review text
            
        Returns:
            dict: Prediction results with sentiment, confidence, probabilities
        """
        # Preprocess and convert to sequence
        max_len = self.model_info['max_len']
        sequence = text_to_sequence(text, self.vocabulary, max_len)
        
        # Convert to tensor
        input_tensor = torch.LongTensor([sequence])
        
        # Predict
        start_time = time.time()
        
        with torch.no_grad():
            output = self.model(input_tensor)
            
            # Convert sigmoid output to probability
            prob_positive = output.item()
            prob_negative = 1 - prob_positive
            
            # Binary classification (threshold = 0.5)
            prediction = 1 if prob_positive > 0.5 else 0
            confidence = prob_positive if prediction == 1 else prob_negative
        
        inference_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Map predictions to labels
        sentiment_map = {0: "negative", 1: "positive"}
        emoji_map = {0: "😡", 1: "😊"}
        
        return {
            "sentiment": sentiment_map[prediction],
            "emoji": emoji_map[prediction],
            "confidence": round(confidence * 100, 2),
            "probabilities": {
                "negative": round(prob_negative * 100, 2),
                "positive": round(prob_positive * 100, 2)
            },
            "prediction_label": prediction,
            "model_version": self.version,
            "model_info": {
                "version": self.version,
                "description": self.config['description'],
                "accuracy": f"{self.config['accuracy']*100:.1f}%",
                "layers": self.config['layers'],
                "hidden_size": self.config['hidden_size'],
                "epochs_trained": self.config['epochs'],
                "use_case": self.config['use_case']
            },
            "inference_time_ms": round(inference_time, 2)
        }
    
    def batch_predict(self, texts, batch_size=16):
        """
        Predict sentiment for multiple texts efficiently
        
        Args:
            texts (list): List of review texts
            batch_size (int): Number of texts to process at once
            
        Returns:
            list: List of prediction results
        """
        results = []
        max_len = self.model_info['max_len']
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # Convert batch to sequences
            sequences = [
                text_to_sequence(text, self.vocabulary, max_len)
                for text in batch
            ]
            
            # Convert to tensor
            input_tensor = torch.LongTensor(sequences)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(input_tensor)
                
                # Convert to probabilities
                probs_positive = outputs.tolist() if len(batch) > 1 else [outputs.item()]
                
                for j, text in enumerate(batch):
                    prob_pos = probs_positive[j]
                    prob_neg = 1 - prob_pos
                    
                    prediction = 1 if prob_pos > 0.5 else 0
                    confidence = prob_pos if prediction == 1 else prob_neg
                    
                    sentiment_map = {0: "negative", 1: "positive"}
                    emoji_map = {0: "😡", 1: "😊"}
                    
                    results.append({
                        "review": text,
                        "sentiment": sentiment_map[prediction],
                        "emoji": emoji_map[prediction],
                        "confidence": round(confidence * 100, 2),
                        "model_version": self.version
                    })
        
        return results

    @classmethod
    def get_available_versions(cls):
        """Get information about all available model versions"""
        return {
            version: {
                "description": config['description'],
                "accuracy": f"{config['accuracy']*100:.1f}%",
                "inference_time": f"{config['inference_time_ms']}ms",
                "use_case": config['use_case'],
                "loaded": version in cls._instances
            }
            for version, config in settings.MODEL_VERSIONS.items()
        }


# ============================================
# PRE-LOAD DEFAULT MODEL (COLD-START MITIGATION)
# ============================================
try:
    print("\n" + "="*70)
    print("🚀 INITIALIZING SENTIMENT ANALYSIS API")
    print("="*70)
    print("⏳ Pre-loading default model to prevent cold starts...")
    
    default_model = ModelVersionManager(version=settings.DEFAULT_MODEL_VERSION)
    
    # Warm-up prediction to fully initialize
    warmup_result = default_model.predict("This is a warmup prediction")
    
    print("✅ Default model ready for serving")
    print(f"✅ Warmup prediction completed in {warmup_result['inference_time_ms']}ms")
    print("="*70 + "\n")
    
except Exception as e:
    print(f"\n❌ WARNING: Could not pre-load default model: {e}")
    print("Models will be loaded on first request")
    print("="*70 + "\n")