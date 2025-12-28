import pytest
import numpy as np
import pandas as pd
import json
import time
from pathlib import Path
import sys
import os

_TF_IMPORT_ERROR = None
try:
    import tensorflow as tf
except Exception as e:
    tf = None
    _TF_IMPORT_ERROR = str(e)

pytestmark = pytest.mark.skipif(tf is None, reason=f"TensorFlow unavailable: {_TF_IMPORT_ERROR}")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

if tf is not None:
    from synthetic_intelligence.predictors.enhanced_predictor import EnhancedTFPredictor
    from synthetic_intelligence.predictors.realtime import TFPredictor
    from models.advanced_optimizer import AdvancedModelOptimizer, ModelConfig

class TestModelOptimization:
    """Comprehensive test suite for model optimization"""
    
    @pytest.fixture
    def sample_data(self):
        """Generate sample test data"""
        np.random.seed(42)
        return np.random.rand(100, 3)
    
    @pytest.fixture
    def enhanced_predictor(self):
        """Create enhanced predictor instance"""
        predictor = EnhancedTFPredictor()
        # Try to load optimized model, fallback to simple if not available
        if not predictor.load_optimized_model():
            # Create a simple model for testing
            model = tf.keras.Sequential([
                tf.keras.layers.Input(shape=(3,)),
                tf.keras.layers.Dense(8, activation='relu'),
                tf.keras.layers.Dense(3, activation='softmax')
            ])
            model.compile(optimizer='adam', loss='categorical_crossentropy')
            
            # Save simple model
            models_dir = Path("./models")
            models_dir.mkdir(exist_ok=True)
            model_path = models_dir / "simple_classifier.keras"
            model.save(str(model_path))
            
            # Load again
            predictor.load_optimized_model()
        
        return predictor
    
    def test_prediction_accuracy(self, enhanced_predictor, sample_data):
        """Test prediction accuracy and consistency"""
        # Test multiple predictions
        predictions = []
        for i in range(5):
            result = enhanced_predictor.predict_proba(sample_data)
            predictions.append(result.probabilities)
        
        # Check consistency (predictions should be very similar for same input)
        for i in range(1, 5):
            np.testing.assert_allclose(predictions[0], predictions[i], rtol=1e-5)
        
        # Check probability constraints
        for pred in predictions:
            assert np.allclose(np.sum(pred, axis=1), 1.0, rtol=1e-5)  # Sum to 1
            assert np.all(pred >= 0)  # Non-negative
            assert np.all(pred <= 1)  # Not greater than 1
    
    def test_prediction_performance(self, enhanced_predictor, sample_data):
        """Test prediction performance metrics"""
        # Single prediction timing
        start_time = time.time()
        result = enhanced_predictor.predict_proba(sample_data[:1])
        single_time = time.time() - start_time
        
        # Batch prediction timing
        start_time = time.time()
        result_batch = enhanced_predictor.predict_proba(sample_data)
        batch_time = time.time() - start_time
        
        # Performance assertions
        assert result.prediction_time < 0.1  # Less than 100ms
        assert single_time < 0.5  # Less than 500ms total
        assert batch_time < 2.0  # Less than 2s for batch
        
        # Throughput calculation
        throughput = len(sample_data) / batch_time
        assert throughput > 50  # At least 50 predictions per second
    
    def test_confidence_scoring(self, enhanced_predictor, sample_data):
        """Test confidence score calculation"""
        result = enhanced_predictor.predict_proba(sample_data)
        
        # Check confidence scores
        assert hasattr(result, 'confidence_scores')
        assert len(result.confidence_scores) == len(sample_data)
        assert np.all(result.confidence_scores >= 0)
        assert np.all(result.confidence_scores <= 1)
        
        # High confidence should correspond to peaked distributions
        high_conf_idx = np.argmax(result.confidence_scores)
        high_conf_pred = result.probabilities[high_conf_idx]
        assert np.max(high_conf_pred) > 0.5  # At least one class > 0.5
    
    def test_uncertainty_estimation(self, enhanced_predictor, sample_data):
        """Test uncertainty estimation"""
        result = enhanced_predictor.predict_proba(sample_data)
        
        assert hasattr(result, 'uncertainty_estimate')
        assert 0 <= result.uncertainty_estimate <= 1
        
        # Test with uniform predictions (should have high uncertainty)
        uniform_pred = np.array([[0.33, 0.34, 0.33]])
        uniform_result = enhanced_predictor.predict_proba(uniform_pred)
        assert uniform_result.uncertainty_estimate > 0.5
    
    def test_feature_importance(self, enhanced_predictor, sample_data):
        """Test feature importance calculation"""
        result = enhanced_predictor.predict_proba(sample_data)
        
        if result.feature_importance:
            # Check that importance scores sum to 1
            total_importance = sum(result.feature_importance.values())
            assert abs(total_importance - 1.0) < 0.1
            
            # Check all features have importance
            assert len(result.feature_importance) > 0
            
            # Check importance values are valid
            for importance in result.feature_importance.values():
                assert 0 <= importance <= 1
    
    def test_edge_cases(self, enhanced_predictor):
        """Test edge cases and error handling"""
        # Test with single sample
        single_sample = np.array([[0.5, 0.5, 0.5]])
        result = enhanced_predictor.predict_proba(single_sample)
        assert result.probabilities.shape == (1, 3)
        
        # Test with extreme values
        extreme_sample = np.array([[0.0, 1.0, 0.0]])
        result = enhanced_predictor.predict_proba(extreme_sample)
        assert result.probabilities.shape == (1, 3)
        
        # Test with pandas DataFrame
        df_sample = pd.DataFrame([[0.3, 0.6, 0.1]], columns=['feat1', 'feat2', 'feat3'])
        result = enhanced_predictor.predict_proba(df_sample)
        assert result.probabilities.shape == (1, 3)
    
    def test_batch_prediction(self, enhanced_predictor, sample_data):
        """Test batch prediction functionality"""
        # Split data into batches
        batch_size = 10
        batches = [sample_data[i:i+batch_size] for i in range(0, len(sample_data), batch_size)]
        
        # Test batch prediction
        results = enhanced_predictor.batch_predict(batches)
        
        assert len(results) == len(batches)
        
        # Check all results are valid
        for result in results:
            assert hasattr(result, 'probabilities')
            assert hasattr(result, 'confidence_scores')
            assert result.probabilities.shape[1] == 3
    
    def test_real_time_prediction(self, enhanced_predictor, sample_data):
        """Test real-time prediction API"""
        result = enhanced_predictor.real_time_predict(sample_data[:1])
        
        # Check response format
        required_keys = ['predictions', 'confidence', 'prediction_time_ms', 'total_time_ms', 'model_version', 'timestamp']
        for key in required_keys:
            assert key in result
        
        # Check data types and ranges
        assert isinstance(result['predictions'], list)
        assert isinstance(result['confidence'], list)
        assert isinstance(result['prediction_time_ms'], float)
        assert result['prediction_time_ms'] > 0
        assert result['prediction_time_ms'] < 1000  # Less than 1 second
    
    def test_model_optimization_training(self):
        """Test model optimization training process"""
        config = ModelConfig(
            input_features=10,
            hidden_layers=[32, 16],
            epochs=2,  # Short training for testing
            batch_size=16
        )
        
        optimizer = AdvancedModelOptimizer(config=config)
        
        # Generate small dataset for testing
        X, y = optimizer.generate_synthetic_data(100)
        
        # Test data generation
        assert X.shape[0] == 100
        assert X.shape[1] == 10
        assert y.shape[0] == 100
        assert y.shape[1] == 3
        
        # Test model creation
        model = optimizer.create_enhanced_model()
        assert isinstance(model, tf.keras.Model)
        
        # Test hyperparameter optimization (limited trials)
        best_params = optimizer.optimize_hyperparameters(n_trials=3)
        assert isinstance(best_params, dict)
    
    def test_registry_updates(self, enhanced_predictor):
        """Test model registry functionality"""
        # Get model info
        info = enhanced_predictor.get_model_info()
        
        # Check required keys
        required_keys = ['model_metrics', 'feature_names', 'prediction_history', 'registry_info']
        for key in required_keys:
            assert key in info
        
        # Check data types
        assert isinstance(info['model_metrics'], dict)
        assert isinstance(info['feature_names'], list)
        assert isinstance(info['prediction_history'], list)
        assert isinstance(info['registry_info'], dict)
    
    def test_performance_benchmarking(self, enhanced_predictor, sample_data):
        """Performance benchmarking test"""
        # Warm up
        _ = enhanced_predictor.predict_proba(sample_data[:1])
        
        # Benchmark
        n_iterations = 100
        start_time = time.time()
        
        for _ in range(n_iterations):
            result = enhanced_predictor.predict_proba(sample_data[:1])
        
        total_time = time.time() - start_time
        avg_time = total_time / n_iterations
        
        # Performance requirements
        assert avg_time < 0.1  # Average < 100ms per prediction
        
        # Throughput
        throughput = n_iterations / total_time
        assert throughput > 10  # At least 10 predictions per second

class TestIntegration:
    """Integration tests for the complete system"""
    
    def test_end_to_end_workflow(self):
        """Test complete end-to-end workflow"""
        # 1. Optimize model
        config = ModelConfig(epochs=2, batch_size=16)
        optimizer = AdvancedModelOptimizer(config=config)
        
        # 2. Create predictor
        predictor = EnhancedTFPredictor()
        
        # 3. Test prediction
        test_data = np.array([[0.6, 0.7, 0.4]])
        result = predictor.predict_proba(test_data)
        
        # 4. Verify results
        assert result.probabilities.shape == (1, 3)
        assert np.allclose(np.sum(result.probabilities), 1.0, rtol=1e-5)

if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
