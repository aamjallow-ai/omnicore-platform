"""
Performance Optimizer for Daily Retraining
Optimizes memory usage, processing speed, and resource allocation
"""

import gc
import psutil
import threading
import time
from typing import Dict, Any, Optional, List
from pathlib import Path
import logging
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp

logger = logging.getLogger(__name__)

class PerformanceOptimizer:
    """Optimizes performance for retraining operations"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.memory_threshold = self.config.get('memory_threshold_mb', 1024)  # 1GB
        self.cpu_threshold = self.config.get('cpu_threshold_percent', 80)
        self.max_workers = self.config.get('max_workers', min(4, mp.cpu_count()))
        
        # Performance metrics
        self.metrics = {
            'memory_usage': [],
            'cpu_usage': [],
            'processing_times': {},
            'optimization_applied': []
        }
        
        # Resource monitoring
        self.monitoring = False
        self.monitor_thread = None
        
    def start_monitoring(self):
        """Start resource monitoring"""
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_resources)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        logger.info("Performance monitoring started")
    
    def stop_monitoring(self):
        """Stop resource monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1)
        logger.info("Performance monitoring stopped")
    
    def _monitor_resources(self):
        """Monitor system resources"""
        while self.monitoring:
            try:
                # Memory usage
                memory = psutil.virtual_memory()
                self.metrics['memory_usage'].append({
                    'timestamp': time.time(),
                    'used_mb': memory.used / (1024 * 1024),
                    'percent': memory.percent
                })
                
                # CPU usage
                cpu_percent = psutil.cpu_percent(interval=1)
                self.metrics['cpu_usage'].append({
                    'timestamp': time.time(),
                    'percent': cpu_percent
                })
                
                # Keep only recent metrics (last 100 entries)
                for key in ['memory_usage', 'cpu_usage']:
                    if len(self.metrics[key]) > 100:
                        self.metrics[key] = self.metrics[key][-100:]
                
                time.sleep(5)  # Monitor every 5 seconds
                
            except Exception as e:
                logger.error(f"Error monitoring resources: {e}")
                time.sleep(10)
    
    def optimize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimize DataFrame memory usage"""
        start_time = time.time()
        original_memory = df.memory_usage(deep=True).sum() / (1024 * 1024)
        
        try:
            # Optimize numeric columns
            for col in df.select_dtypes(include=['int64']).columns:
                df[col] = pd.to_numeric(df[col], downcast='integer')
            
            for col in df.select_dtypes(include=['float64']).columns:
                df[col] = pd.to_numeric(df[col], downcast='float')
            
            # Optimize object columns
            for col in df.select_dtypes(include=['object']).columns:
                if df[col].nunique() / len(df) < 0.5:  # If less than 50% unique values
                    df[col] = df[col].astype('category')
            
            # Remove unnecessary columns if memory is high
            if self._check_memory_usage():
                df = self._remove_low_importance_columns(df)
            
            optimized_memory = df.memory_usage(deep=True).sum() / (1024 * 1024)
            reduction = ((original_memory - optimized_memory) / original_memory) * 100
            
            processing_time = time.time() - start_time
            self.metrics['processing_times']['dataframe_optimization'] = processing_time
            
            logger.info(f"DataFrame optimized: {reduction:.1f}% memory reduction "
                       f"({original_memory:.1f}MB -> {optimized_memory:.1f}MB) "
                       f"in {processing_time:.2f}s")
            
            self.metrics['optimization_applied'].append({
                'type': 'dataframe_optimization',
                'memory_reduction_percent': reduction,
                'processing_time': processing_time
            })
            
            return df
            
        except Exception as e:
            logger.error(f"Error optimizing DataFrame: {e}")
            return df
    
    def _remove_low_importance_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove columns with low importance for memory optimization"""
        # Define low importance columns (customize based on your needs)
        low_importance_cols = []
        
        for col in df.columns:
            # Remove columns with too many missing values
            if df[col].isnull().sum() / len(df) > 0.8:
                low_importance_cols.append(col)
            
            # Remove columns with very low variance
            if df[col].dtype in ['int64', 'float64']:
                if df[col].var() < 0.01:
                    low_importance_cols.append(col)
        
        if low_importance_cols:
            df = df.drop(columns=low_importance_cols)
            logger.info(f"Removed {len(low_importance_cols)} low importance columns")
        
        return df
    
    def optimize_model_training(self, training_func, *args, **kwargs):
        """Optimize model training with parallel processing"""
        start_time = time.time()
        
        try:
            # Check if we should use parallel processing
            if self._should_use_parallel_processing():
                result = self._parallel_model_training(training_func, *args, **kwargs)
            else:
                result = training_func(*args, **kwargs)
            
            processing_time = time.time() - start_time
            self.metrics['processing_times']['model_training'] = processing_time
            
            return result
            
        except Exception as e:
            logger.error(f"Error in optimized model training: {e}")
            # Fallback to regular training
            return training_func(*args, **kwargs)
    
    def _should_use_parallel_processing(self) -> bool:
        """Determine if parallel processing should be used"""
        # Check CPU usage
        recent_cpu = self._get_recent_cpu_usage()
        if recent_cpu and recent_cpu > self.cpu_threshold:
            return False
        
        # Check memory usage
        if self._check_memory_usage():
            return False
        
        # Check if we have multiple CPU cores
        return mp.cpu_count() > 1
    
    def _parallel_model_training(self, training_func, *args, **kwargs):
        """Execute model training in parallel"""
        # This is a simplified example - you'd need to adapt based on your specific models
        logger.info(f"Using parallel processing with {self.max_workers} workers")
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future = executor.submit(training_func, *args, **kwargs)
            result = future.result()
        
        return result
    
    def _check_memory_usage(self) -> bool:
        """Check if memory usage is above threshold"""
        memory = psutil.virtual_memory()
        return memory.used / (1024 * 1024) > self.memory_threshold
    
    def _get_recent_cpu_usage(self) -> Optional[float]:
        """Get recent CPU usage average"""
        if not self.metrics['cpu_usage']:
            return None
        
        recent_entries = self.metrics['cpu_usage'][-5:]  # Last 5 entries
        return sum(entry['percent'] for entry in recent_entries) / len(recent_entries)
    
    def get_performance_report(self):
        """Get performance report"""
        return {
            'metrics': self.metrics,
            'summary': {
                'avg_memory_usage_mb': np.mean([m['used_mb'] for m in self.metrics['memory_usage']]) if self.metrics['memory_usage'] else 0,
                'max_memory_usage_mb': np.max([m['used_mb'] for m in self.metrics['memory_usage']]) if self.metrics['memory_usage'] else 0,
                'avg_cpu_usage_percent': np.mean([m['percent'] for m in self.metrics['cpu_usage']]) if self.metrics['cpu_usage'] else 0,
                'max_cpu_usage_percent': np.max([m['percent'] for m in self.metrics['cpu_usage']]) if self.metrics['cpu_usage'] else 0,
            }
        }

    def cleanup_memory(self):
        """Force garbage collection"""
        gc.collect()
    
    def _calculate_avg_memory_usage(self) -> float:
        """Calculate average memory usage"""
        if not self.metrics['memory_usage']:
            return 0.0
        
        return sum(entry['percent'] for entry in self.metrics['memory_usage']) / len(self.metrics['memory_usage'])
    
    def _calculate_avg_cpu_usage(self) -> float:
        """Calculate average CPU usage"""
        if not self.metrics['cpu_usage']:
            return 0.0
        
        return sum(entry['percent'] for entry in self.metrics['cpu_usage']) / len(self.metrics['cpu_usage'])
    
    def _generate_recommendations(self) -> List[str]:
        """Generate performance recommendations"""
        recommendations = []
        
        avg_memory = self._calculate_avg_memory_usage()
        avg_cpu = self._calculate_avg_cpu_usage()
        
        if avg_memory > 80:
            recommendations.append("Consider increasing memory threshold or reducing batch sizes")
        
        if avg_cpu > 70:
            recommendations.append("Consider reducing parallel processing or optimizing algorithms")
        
        if len(self.metrics['processing_times']) > 0:
            max_time = max(self.metrics['processing_times'].values())
            if max_time > 300:  # 5 minutes
                recommendations.append("Consider implementing incremental learning or model caching")
        
        if not recommendations:
            recommendations.append("Performance is optimal")
        
        return recommendations