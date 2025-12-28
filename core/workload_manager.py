import asyncio
import logging
import psutil
from typing import List, Dict, Any
from OmniCore.core.resource_manager import ResourceMonitor
from OmniCore.adapters.universal import UniversalAdapter

logger = logging.getLogger("WorkloadManager")

class WorkloadManager:
    """
    Manages the concurrent execution of adapters to ensure efficient resource usage
    and high-quality results.
    """
    
    def __init__(self, resource_monitor: ResourceMonitor):
        self.resource_monitor = resource_monitor
        # Max concurrent heavy tasks (e.g., Python apps)
        self.max_concurrent_heavy = 3
        # Max concurrent light tasks (e.g., indexing)
        self.max_concurrent_light = 10
        
        self.running_tasks = []
        self.results = {}
        
    async def execute_batch(self, adapters: List[UniversalAdapter]) -> Dict[str, Any]:
        """
        Execute a batch of adapters concurrently, respecting resource limits.
        """
        logger.info(f"WorkloadManager: Scheduling {len(adapters)} adapters...")
        
        queue = asyncio.Queue()
        for adapter in adapters:
            await queue.put(adapter)
            
        workers = [asyncio.create_task(self._worker(f"Worker-{i}", queue)) 
                   for i in range(self.max_concurrent_heavy)]
        
        await queue.join()
        
        # Cancel workers once queue is empty
        for worker in workers:
            worker.cancel()
            
        logger.info("WorkloadManager: Batch execution completed.")
        return self.results

    async def _worker(self, name: str, queue: asyncio.Queue):
        """
        Worker that picks tasks from queue and executes them when resources allow.
        """
        while True:
            try:
                # Get a "unit of work"
                adapter = await queue.get()
                
                # Check resource cost
                cost = adapter.estimate_resource_cost()
                
                # Resource Gatekeeping
                while self.resource_monitor.should_throttle():
                    logger.info(f"{name}: Resources constrained. Waiting to run {adapter.name}...")
                    await asyncio.sleep(5)
                
                logger.info(f"{name}: Activating {adapter.name} (Est. Cost: {cost})")
                
                try:
                    # Execute with a timeout to prevent zombie processes
                    result = await asyncio.wait_for(adapter.activate(), timeout=300)
                    self.results[adapter.name] = result
                    
                    # Verify Quality
                    self._verify_quality(adapter.name, result)
                    
                except asyncio.TimeoutError:
                    logger.error(f"{name}: Timeout activating {adapter.name}")
                    self.results[adapter.name] = "timeout"
                except Exception as e:
                    logger.error(f"{name}: Error in {adapter.name}: {e}")
                    self.results[adapter.name] = f"error: {str(e)}"
                
                # Notify queue that this item is done
                queue.task_done()
                
                # Small cooldown to let resources settle
                await asyncio.sleep(1)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"{name}: Worker crashed: {e}")
                
    def _verify_quality(self, name: str, result: Any):
        """
        Check the result for quality consistency.
        """
        if isinstance(result, dict) and "error" in result:
            logger.warning(f"Quality Check: {name} reported an internal error.")
        elif result is None:
            logger.warning(f"Quality Check: {name} returned No Data.")
        else:
            logger.info(f"Quality Check: {name} passed.")

    def aggregate_results(self) -> Dict[str, Any]:
        """
        Aggregate and cross-reference results for consistency.
        """
        # Example: Check if multiple systems reported similar data
        return self.results
