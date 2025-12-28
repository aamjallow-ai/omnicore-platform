"""
Model Cache System for Performance Optimization
Caches trained models and intermediate results to speed up retraining
"""

import pickle
import json
import hashlib
import time
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class ModelCache:
    """Caches models and training artifacts for performance optimization"""
    
    def __init__(self, cache_dir: str = "cache", max_cache_size_mb: int = 1024):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.max_cache_size_mb = max_cache_size_mb
        
        # Cache metadata
        self.metadata_file = self.cache_dir / "cache_metadata.json"
        self.metadata = self._load_metadata()
        
        # Cache statistics
        self.cache_hits = 0
        self.cache_misses = 0
        
    def _load_metadata(self) -> Dict[str, Any]:
        """Load cache metadata"""
        try:
            if self.metadata_file.exists():
                with open(self.metadata_file, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Error loading cache metadata: {e}")
        
        return {
            'entries': {},
            'created': datetime.now().isoformat(),
            'last_cleanup': datetime.now().isoformat()
        }
    
    def _save_metadata(self):
        """Save cache metadata"""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving cache metadata: {e}")
    
    def _generate_cache_key(self, data: Any, prefix: str = "") -> str:
        """Generate a unique cache key for data"""
        # Create a hash of the data
        if isinstance(data, pd.DataFrame):
            # For DataFrames, use shape and column info
            key_data = f"{data.shape}_{list(data.columns)}_{data.dtypes.to_dict()}"
        elif isinstance(data, np.ndarray):
            # For arrays, use shape and some sample values
            key_data = f"{data.shape}_{data.dtype}_{np.mean(data) if data.size > 0 else 0}"
        elif isinstance(data, dict):
            # For dictionaries, use sorted key-value pairs
            key_data = str(sorted(data.items()))
        else:
            # For other types, convert to string
            key_data = str(data)
        
        # Add prefix and create hash
        full_key = f"{prefix}_{key_data}"
        return hashlib.md5(full_key.encode()).hexdigest()
    
    def cache_model(self, model: Any, model_name: str, 
                   training_data_hash: str, config: Dict[str, Any]) -> str:
        """Cache a trained model"""
        cache_key = f"model_{model_name}_{training_data_hash}"
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        
        try:
            # Save model
            with open(cache_file, 'wb') as f:
                pickle.dump(model, f)
            
            # Update metadata
            self.metadata['entries'][cache_key] = {
                'type': 'model',
                'model_name': model_name,
                'file_path': str(cache_file),
                'file_size_mb': cache_file.stat().st_size / (1024 * 1024),
                'created': datetime.now().isoformat(),
                'training_data_hash': training_data_hash,
                'config': config,
                'access_count': 0,
                'last_accessed': datetime.now().isoformat()
            }
            
            self._save_metadata()
            logger.info(f"Cached model {model_name} with key {cache_key}")
            
            return cache_key
            
        except Exception as e:
            logger.error(f"Error caching model {model_name}: {e}")
            return None
    
    def get_cached_model(self, model_name: str, 
                        training_data_hash: str) -> Optional[Any]:
        """Retrieve a cached model"""
        cache_key = f"model_{model_name}_{training_data_hash}"
        
        if cache_key not in self.metadata['entries']:
            self.cache_misses += 1
            return None
        
        cache_file = Path(self.metadata['entries'][cache_key]['file_path'])
        
        if not cache_file.exists():
            logger.warning(f"Cache file missing for key {cache_key}")
            self.cache_misses += 1
            return None
        
        try:
            # Load model
            with open(cache_file, 'rb') as f:
                model = pickle.load(f)
            
            # Update access statistics
            self.metadata['entries'][cache_key]['access_count'] += 1
            self.metadata['entries'][cache_key]['last_accessed'] = datetime.now().isoformat()
            self._save_metadata()
            
            self.cache_hits += 1
            logger.info(f"Cache hit for model {model_name}")
            
            return model
            
        except Exception as e:
            logger.error(f"Error loading cached model {model_name}: {e}")
            self.cache_misses += 1
            return None
    
    def cache_features(self, features: np.ndarray, labels: np.ndarray,
                      data_hash: str) -> str:
        """Cache processed features"""
        cache_key = f"features_{data_hash}"
        cache_file = self.cache_dir / f"{cache_key}.npz"
        
        try:
            # Save features and labels
            np.savez_compressed(cache_file, features=features, labels=labels)
            
            # Update metadata
            self.metadata['entries'][cache_key] = {
                'type': 'features',
                'file_path': str(cache_file),
                'file_size_mb': cache_file.stat().st_size / (1024 * 1024),
                'created': datetime.now().isoformat(),
                'data_hash': data_hash,
                'feature_shape': features.shape,
                'label_shape': labels.shape,
                'access_count': 0,
                'last_accessed': datetime.now().isoformat()
            }
            
            self._save_metadata()
            logger.info(f"Cached features with key {cache_key}")
            
            return cache_key
            
        except Exception as e:
            logger.error(f"Error caching features: {e}")
            return None
    
    def get_cached_features(self, data_hash: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Retrieve cached features"""
        cache_key = f"features_{data_hash}"
        
        if cache_key not in self.metadata['entries']:
            self.cache_misses += 1
            return None
        
        cache_file = Path(self.metadata['entries'][cache_key]['file_path'])
        
        if not cache_file.exists():
            logger.warning(f"Cache file missing for key {cache_key}")
            self.cache_misses += 1
            return None
        
        try:
            # Load features
            data = np.load(cache_file)
            features = data['features']
            labels = data['labels']
            
            # Update access statistics
            self.metadata['entries'][cache_key]['access_count'] += 1
            self.metadata['entries'][cache_key]['last_accessed'] = datetime.now().isoformat()
            self._save_metadata()
            
            self.cache_hits += 1
            logger.info(f"Cache hit for features")
            
            return features, labels
            
        except Exception as e:
            logger.error(f"Error loading cached features: {e}")
            self.cache_misses += 1
            return None
    
    def cache_training_results(self, results: Dict[str, Any], 
                             experiment_hash: str) -> str:
        """Cache training results and metrics"""
        cache_key = f"results_{experiment_hash}"
        cache_file = self.cache_dir / f"{cache_key}.json"
        
        try:
            # Save results
            with open(cache_file, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            # Update metadata
            self.metadata['entries'][cache_key] = {
                'type': 'results',
                'file_path': str(cache_file),
                'file_size_mb': cache_file.stat().st_size / (1024 * 1024),
                'created': datetime.now().isoformat(),
                'experiment_hash': experiment_hash,
                'access_count': 0,
                'last_accessed': datetime.now().isoformat()
            }
            
            self._save_metadata()
            logger.info(f"Cached training results with key {cache_key}")
            
            return cache_key
            
        except Exception as e:
            logger.error(f"Error caching training results: {e}")
            return None
    
    def get_cached_results(self, experiment_hash: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached training results"""
        cache_key = f"results_{experiment_hash}"
        
        if cache_key not in self.metadata['entries']:
            self.cache_misses += 1
            return None
        
        cache_file = Path(self.metadata['entries'][cache_key]['file_path'])
        
        if not cache_file.exists():
            logger.warning(f"Cache file missing for key {cache_key}")
            self.cache_misses += 1
            return None
        
        try:
            # Load results
            with open(cache_file, 'r') as f:
                results = json.load(f)
            
            # Update access statistics
            self.metadata['entries'][cache_key]['access_count'] += 1
            self.metadata['entries'][cache_key]['last_accessed'] = datetime.now().isoformat()
            self._save_metadata()
            
            self.cache_hits += 1
            logger.info(f"Cache hit for training results")
            
            return results
            
        except Exception as e:
            logger.error(f"Error loading cached results: {e}")
            self.cache_misses += 1
            return None
    
    def cleanup_cache(self, max_age_days: int = 7, force: bool = False):
        """Clean up old cache entries"""
        logger.info("Starting cache cleanup...")
        
        current_time = datetime.now()
        removed_count = 0
        freed_space_mb = 0
        
        entries_to_remove = []
        
        for cache_key, entry in self.metadata['entries'].items():
            try:
                created_time = datetime.fromisoformat(entry['created'])
                age_days = (current_time - created_time).days
                
                should_remove = False
                
                if force or age_days > max_age_days:
                    should_remove = True
                elif entry.get('access_count', 0) == 0 and age_days > 1:
                    # Remove unused entries older than 1 day
                    should_remove = True
                
                if should_remove:
                    cache_file = Path(entry['file_path'])
                    if cache_file.exists():
                        file_size_mb = entry.get('file_size_mb', 0)
                        cache_file.unlink()
                        freed_space_mb += file_size_mb
                        removed_count += 1
                    
                    entries_to_remove.append(cache_key)
                    
            except Exception as e:
                logger.warning(f"Error processing cache entry {cache_key}: {e}")
                entries_to_remove.append(cache_key)
        
        # Remove entries from metadata
        for cache_key in entries_to_remove:
            del self.metadata['entries'][cache_key]
        
        # Update cleanup timestamp
        self.metadata['last_cleanup'] = current_time.isoformat()
        self._save_metadata()
        
        logger.info(f"Cache cleanup completed: removed {removed_count} entries, "
                   f"freed {freed_space_mb:.1f}MB")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total_entries = len(self.metadata['entries'])
        total_size_mb = sum(entry.get('file_size_mb', 0) 
                           for entry in self.metadata['entries'].values())
        
        # Calculate hit rate
        total_requests = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total_requests * 100) if total_requests > 0 else 0
        
        # Count by type
        type_counts = {}
        for entry in self.metadata['entries'].values():
            entry_type = entry.get('type', 'unknown')
            type_counts[entry_type] = type_counts.get(entry_type, 0) + 1
        
        return {
            'total_entries': total_entries,
            'total_size_mb': total_size_mb,
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'hit_rate_percent': hit_rate,
            'type_counts': type_counts,
            'created': self.metadata.get('created'),
            'last_cleanup': self.metadata.get('last_cleanup')
        }
    
    def invalidate_cache(self, pattern: str = None):
        """Invalidate cache entries matching pattern"""
        if pattern is None:
            # Clear all cache
            entries_to_remove = list(self.metadata['entries'].keys())
        else:
            # Clear entries matching pattern
            entries_to_remove = [key for key in self.metadata['entries'].keys() 
                               if pattern in key]
        
        removed_count = 0
        for cache_key in entries_to_remove:
            try:
                entry = self.metadata['entries'][cache_key]
                cache_file = Path(entry['file_path'])
                if cache_file.exists():
                    cache_file.unlink()
                del self.metadata['entries'][cache_key]
                removed_count += 1
            except Exception as e:
                logger.warning(f"Error removing cache entry {cache_key}: {e}")
        
        self._save_metadata()
        logger.info(f"Invalidated {removed_count} cache entries")
    
    def optimize_cache_size(self):
        """Optimize cache size by removing least used entries"""
        current_size_mb = sum(entry.get('file_size_mb', 0) 
                             for entry in self.metadata['entries'].values())
        
        if current_size_mb <= self.max_cache_size_mb:
            return
        
        logger.info(f"Cache size ({current_size_mb:.1f}MB) exceeds limit "
                   f"({self.max_cache_size_mb}MB), optimizing...")
        
        # Sort entries by access count and last accessed time
        entries = list(self.metadata['entries'].items())
        entries.sort(key=lambda x: (
            x[1].get('access_count', 0),
            x[1].get('last_accessed', '1970-01-01')
        ))
        
        # Remove least used entries until under limit
        removed_count = 0
        for cache_key, entry in entries:
            if current_size_mb <= self.max_cache_size_mb:
                break
            
            try:
                cache_file = Path(entry['file_path'])
                if cache_file.exists():
                    file_size_mb = entry.get('file_size_mb', 0)
                    cache_file.unlink()
                    current_size_mb -= file_size_mb
                    removed_count += 1
                
                del self.metadata['entries'][cache_key]
                
            except Exception as e:
                logger.warning(f"Error removing cache entry {cache_key}: {e}")
        
        self._save_metadata()
        logger.info(f"Cache optimization completed: removed {removed_count} entries")


class IncrementalLearningCache:
    """Cache for incremental learning to avoid full retraining"""
    
    def __init__(self, cache_dir: str = "incremental_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
    def save_model_state(self, model: Any, model_name: str, 
                        data_version: str) -> bool:
        """Save model state for incremental learning"""
        try:
            state_file = self.cache_dir / f"{model_name}_{data_version}_state.pkl"
            
            with open(state_file, 'wb') as f:
                pickle.dump({
                    'model': model,
                    'model_name': model_name,
                    'data_version': data_version,
                    'timestamp': datetime.now().isoformat()
                }, f)
            
            logger.info(f"Saved incremental state for {model_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving incremental state: {e}")
            return False
    
    def load_model_state(self, model_name: str, 
                        data_version: str) -> Optional[Any]:
        """Load model state for incremental learning"""
        try:
            state_file = self.cache_dir / f"{model_name}_{data_version}_state.pkl"
            
            if not state_file.exists():
                return None
            
            with open(state_file, 'rb') as f:
                state = pickle.load(f)
            
            logger.info(f"Loaded incremental state for {model_name}")
            return state['model']
            
        except Exception as e:
            logger.error(f"Error loading incremental state: {e}")
            return None