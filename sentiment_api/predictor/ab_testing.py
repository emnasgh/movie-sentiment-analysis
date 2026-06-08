"""
A/B Testing Manager for Model Serving
Handles experiment configuration, traffic routing, and metrics tracking
"""
import random
from datetime import datetime
from django.conf import settings
import json
import os

class ABTestManager:
    """Manages A/B testing experiments for model versions"""
    
    def __init__(self):
        self.enabled = settings.AB_TESTING_ENABLED
        self.strategy = settings.AB_TESTING_STRATEGY
        self.traffic_split = settings.AB_TRAFFIC_SPLIT
        self.results = []
        self.results_file = 'ab_test_results.jsonl'
    
    def select_variant(self, user_id=None, force_version=None):
        """
        Select model version based on A/B testing strategy
        
        Args:
            user_id: Optional user identifier for consistent assignment
            force_version: Force specific version (overrides A/B testing)
            
        Returns:
            Model version string (e.g., "v1.0")
        """
        # If specific version requested, use it
        if force_version and force_version in settings.MODEL_VERSIONS:
            return force_version
        
        # If A/B testing disabled, return default
        if not self.enabled:
            return settings.DEFAULT_MODEL_VERSION
        
        # Apply A/B testing strategy
        if self.strategy == "random":
            return self._random_assignment()
        
        elif self.strategy == "user_based" and user_id:
            return self._user_based_assignment(user_id)
        
        elif self.strategy == "performance_based":
            return self._performance_based_assignment()
        
        else:
            return self._random_assignment()
    
    def _random_assignment(self):
        """Randomly assign variant based on traffic split percentages"""
        rand = random.randint(1, 100)
        cumulative = 0
        
        for version, percentage in self.traffic_split.items():
            cumulative += percentage
            if rand <= cumulative:
                return version
        
        return settings.DEFAULT_MODEL_VERSION
    
    def _user_based_assignment(self, user_id):
        """Consistent assignment based on user ID hash"""
        hash_value = hash(user_id)
        versions = list(self.traffic_split.keys())
        return versions[hash_value % len(versions)]
    
    def _performance_based_assignment(self):
        """
        Assign based on historical performance
        (Simplified: uses accuracy from config)
        """
        # Get version with highest accuracy
        best_version = max(
            settings.MODEL_VERSIONS.items(),
            key=lambda x: x[1]['accuracy']
        )[0]
        return best_version
    
    def log_result(self, 
                   variant,
                   user_id,
                   prediction,
                   confidence,
                   inference_time,
                   review_text=None,
                   actual_label=None):
        """
        Log A/B test result for analysis
        
        Args:
            variant: Model version used
            user_id: User identifier
            prediction: Model prediction
            confidence: Prediction confidence
            inference_time: Inference time in ms
            review_text: Input review (optional)
            actual_label: Ground truth label (optional)
        """
        result = {
            "timestamp": datetime.now().isoformat(),
            "variant": variant,
            "user_id": user_id or "anonymous",
            "prediction": prediction,
            "confidence": confidence,
            "inference_time_ms": inference_time,
            "actual_label": actual_label,
            "review_length": len(review_text) if review_text else 0
        }
        
        self.results.append(result)
        
        # Save periodically (every 10 results)
        if len(self.results) >= 10:
            self._save_results()
    
    def _save_results(self):
        """Save results to file (JSONL format)"""
        try:
            with open(self.results_file, 'a') as f:
                for result in self.results:
                    f.write(json.dumps(result) + '\n')
            self.results = []  # Clear after saving
        except Exception as e:
            print(f"Warning: Could not save A/B test results: {e}")
    
    def get_experiment_stats(self):
        """Get statistics for current A/B test experiment"""
        if not os.path.exists(self.results_file):
            return {
                "status": "no_data",
                "message": "No experiment data available yet"
            }
        
        stats = {}
        variant_data = {}
        
        try:
            with open(self.results_file, 'r') as f:
                for line in f:
                    result = json.loads(line)
                    variant = result['variant']
                    
                    if variant not in variant_data:
                        variant_data[variant] = {
                            "count": 0,
                            "total_confidence": 0,
                            "total_inference_time": 0
                        }
                    
                    variant_data[variant]["count"] += 1
                    variant_data[variant]["total_confidence"] += result['confidence']
                    variant_data[variant]["total_inference_time"] += result['inference_time_ms']
            
            # Calculate averages
            for variant, data in variant_data.items():
                if data["count"] > 0:
                    stats[variant] = {
                        "requests": data["count"],
                        "avg_confidence": round(data["total_confidence"] / data["count"], 2),
                        "avg_inference_time_ms": round(data["total_inference_time"] / data["count"], 2),
                        "expected_accuracy": f"{settings.MODEL_VERSIONS[variant]['accuracy']*100:.1f}%"
                    }
            
            return {
                "status": "active",
                "experiment_name": "model_version_comparison",
                "strategy": self.strategy,
                "traffic_split": self.traffic_split,
                "statistics": stats
            }
        
        except Exception as e:
            return {
                "status": "error",
                "message": f"Error reading experiment data: {str(e)}"
            }

# Initialize global AB test manager
ab_manager = ABTestManager()