"""
Batch Processor for Efficient Data Handling
Processes large datasets in optimized batches to reduce memory usage
"""

import pandas as pd
import numpy as np
from typing import Iterator, List, Dict, Any, Optional, Tuple
import logging
from pathlib import Path
import time
import gc

logger = logging.getLogger(__name__)

class BatchProcessor:
    """Processes data in optimized batches for memory efficiency"""
    
    def __init__(self, batch_size: int = 1000, memory_limit_mb: int = 512):
        self.batch_size = batch_size
        self.memory_limit_mb = memory_limit_mb
        self.processed_batches = 0
        self.total_processing_time = 0.0
        
    def process_dataframe_batches(self, df: pd.DataFrame, 
                                processing_func: callable,
                                **kwargs) -> List[Any]:
        """Process DataFrame in batches"""
        results = []
        total_rows = len(df)
        
        logger.info(f"Processing {total_rows} rows in batches of {self.batch_size}")
        
        start_time = time.time()
        
        try:
            for i in range(0, total_rows, self.batch_size):
                batch_start = time.time()
                
                # Get batch
                end_idx = min(i + self.batch_size, total_rows)
                batch = df.iloc[i:end_idx].copy()
                
                # Process batch
                batch_result = processing_func(batch, **kwargs)
                results.append(batch_result)
                
                # Update metrics
                self.processed_batches += 1
                batch_time = time.time() - batch_start
                
                # Log progress
                progress = (end_idx / total_rows) * 100
                logger.info(f"Processed batch {self.processed_batches}: "
                           f"{progress:.1f}% complete ({end_idx}/{total_rows} rows) "
                           f"in {batch_time:.2f}s")
                
                # Memory cleanup after each batch
                del batch
                gc.collect()
                
                # Check memory usage
                self._check_memory_usage()
                
        except Exception as e:
            logger.error(f"Error processing batch {self.processed_batches}: {e}")
            raise
        
        finally:
            self.total_processing_time = time.time() - start_time
            logger.info(f"Batch processing completed: {self.processed_batches} batches "
                       f"in {self.total_processing_time:.2f}s")
        
        return results
    
    def process_feature_batches(self, X: np.ndarray, y: np.ndarray,
                              processing_func: callable,
                              **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        """Process feature arrays in batches"""
        total_samples = X.shape[0]
        processed_X = []
        processed_y = []
        
        logger.info(f"Processing {total_samples} samples in feature batches")
        
        for i in range(0, total_samples, self.batch_size):
            end_idx = min(i + self.batch_size, total_samples)
            
            # Get batch
            X_batch = X[i:end_idx]
            y_batch = y[i:end_idx] if y is not None else None
            
            # Process batch
            X_processed, y_processed = processing_func(X_batch, y_batch, **kwargs)
            
            processed_X.append(X_processed)
            if y_processed is not None:
                processed_y.append(y_processed)
            
            # Memory cleanup
            del X_batch, y_batch
            gc.collect()
        
        # Combine results
        final_X = np.vstack(processed_X) if processed_X else None
        final_y = np.hstack(processed_y) if processed_y else None
        
        return final_X, final_y
    
    def create_data_generator(self, df: pd.DataFrame) -> Iterator[pd.DataFrame]:
        """Create a generator for batch processing"""
        total_rows = len(df)
        
        for i in range(0, total_rows, self.batch_size):
            end_idx = min(i + self.batch_size, total_rows)
            yield df.iloc[i:end_idx].copy()
    
    def process_large_csv(self, file_path: str, 
                         processing_func: callable,
                         chunksize: Optional[int] = None,
                         **kwargs) -> List[Any]:
        """Process large CSV files in chunks"""
        if chunksize is None:
            chunksize = self.batch_size
        
        results = []
        chunk_count = 0
        
        logger.info(f"Processing large CSV file: {file_path}")
        
        try:
            for chunk in pd.read_csv(file_path, chunksize=chunksize):
                chunk_start = time.time()
                
                # Process chunk
                chunk_result = processing_func(chunk, **kwargs)
                results.append(chunk_result)
                
                chunk_count += 1
                chunk_time = time.time() - chunk_start
                
                logger.info(f"Processed chunk {chunk_count}: "
                           f"{len(chunk)} rows in {chunk_time:.2f}s")
                
                # Memory cleanup
                del chunk
                gc.collect()
                
        except Exception as e:
            logger.error(f"Error processing CSV chunk {chunk_count}: {e}")
            raise
        
        logger.info(f"CSV processing completed: {chunk_count} chunks processed")
        return results
    
    def optimize_batch_size(self, sample_df: pd.DataFrame, 
                           processing_func: callable,
                           target_time_per_batch: float = 5.0) -> int:
        """Automatically optimize batch size based on processing time"""
        logger.info("Optimizing batch size...")
        
        # Test different batch sizes
        test_sizes = [100, 500, 1000, 2000, 5000]
        best_size = self.batch_size
        best_throughput = 0
        
        for test_size in test_sizes:
            if test_size > len(sample_df):
                continue
                
            # Test with sample data
            test_batch = sample_df.head(test_size).copy()
            
            start_time = time.time()
            try:
                processing_func(test_batch)
                processing_time = time.time() - start_time
                
                # Calculate throughput (rows per second)
                throughput = test_size / processing_time
                
                logger.info(f"Batch size {test_size}: {processing_time:.2f}s, "
                           f"throughput: {throughput:.1f} rows/s")
                
                # Check if this is better and within time limit
                if (throughput > best_throughput and 
                    processing_time <= target_time_per_batch):
                    best_throughput = throughput
                    best_size = test_size
                    
            except Exception as e:
                logger.warning(f"Failed to test batch size {test_size}: {e}")
            
            finally:
                del test_batch
                gc.collect()
        
        logger.info(f"Optimal batch size: {best_size} "
                   f"(throughput: {best_throughput:.1f} rows/s)")
        
        self.batch_size = best_size
        return best_size
    
    def _check_memory_usage(self):
        """Check and log memory usage"""
        try:
            import psutil
            memory = psutil.virtual_memory()
            memory_mb = memory.used / (1024 * 1024)
            
            if memory_mb > self.memory_limit_mb * 1024:  # Convert to MB
                logger.warning(f"High memory usage detected: {memory_mb:.1f}MB "
                              f"(limit: {self.memory_limit_mb * 1024}MB)")
                
                # Force garbage collection
                gc.collect()
                
        except ImportError:
            # psutil not available, skip memory check
            pass
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        avg_time_per_batch = (self.total_processing_time / self.processed_batches 
                             if self.processed_batches > 0 else 0)
        
        return {
            'processed_batches': self.processed_batches,
            'total_processing_time': self.total_processing_time,
            'average_time_per_batch': avg_time_per_batch,
            'current_batch_size': self.batch_size,
            'memory_limit_mb': self.memory_limit_mb
        }
    
    def reset_stats(self):
        """Reset processing statistics"""
        self.processed_batches = 0
        self.total_processing_time = 0.0


class StreamProcessor:
    """Process data streams efficiently"""
    
    def __init__(self, buffer_size: int = 1000):
        self.buffer_size = buffer_size
        self.buffer = []
        self.processed_count = 0
        
    def add_to_stream(self, data: Any, processing_func: callable = None) -> Optional[Any]:
        """Add data to stream and process when buffer is full"""
        self.buffer.append(data)
        
        if len(self.buffer) >= self.buffer_size:
            return self.flush_buffer(processing_func)
        
        return None
    
    def flush_buffer(self, processing_func: callable = None) -> Optional[Any]:
        """Process and clear the buffer"""
        if not self.buffer:
            return None
        
        try:
            if processing_func:
                result = processing_func(self.buffer.copy())
            else:
                result = self.buffer.copy()
            
            self.processed_count += len(self.buffer)
            self.buffer.clear()
            
            # Memory cleanup
            gc.collect()
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing stream buffer: {e}")
            raise
    
    def get_stream_stats(self) -> Dict[str, Any]:
        """Get stream processing statistics"""
        return {
            'processed_count': self.processed_count,
            'buffer_size': len(self.buffer),
            'buffer_capacity': self.buffer_size
        }