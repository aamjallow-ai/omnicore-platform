import psutil
import logging
import time

logger = logging.getLogger(__name__)

class ResourceMonitor:
    """
    Monitors system resources to ensure OmniCore runs smoothly 
    without abusing resources for user tasks.
    """
    
    def __init__(self, cpu_threshold=60.0, memory_threshold=75.0):
        self.cpu_threshold = cpu_threshold
        self.memory_threshold = memory_threshold
        self.last_check = 0
        self.check_interval = 5
        logger.info(f"ResourceMonitor initialized (CPU Limit: {cpu_threshold}%, RAM Limit: {memory_threshold}%)")

    def should_throttle(self) -> bool:
        """Check if OmniCore should throttle its operations."""
        current_time = time.time()
        if current_time - self.last_check < self.check_interval:
            return False # Avoid spamming checks
        
        self.last_check = current_time
        
        # Check CPU
        cpu_usage = psutil.cpu_percent(interval=0.5)
        if cpu_usage > self.cpu_threshold:
            logger.warning(f"High CPU usage detected ({cpu_usage}%). Throttling OmniCore.")
            return True
            
        # Check Memory
        memory = psutil.virtual_memory()
        if memory.percent > self.memory_threshold:
            logger.warning(f"High Memory usage detected ({memory.percent}%). Throttling OmniCore.")
            return True
            
        return False

    def wait_for_resources(self):
        """Block until resources are available."""
        while self.should_throttle():
            logger.info("Resources constrained. Waiting for 10 seconds...")
            time.sleep(10)
