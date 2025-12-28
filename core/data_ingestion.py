import asyncio
import logging
from typing import Dict, Any, List
from pathlib import Path

logger = logging.getLogger("DataIngestionService")

class DataIngestionService:
    """
    Central service to ingest data from all identified sources.
    Uses the UniversalAdapter system to find data, then unifies it.
    """
    
    def __init__(self, discovery_module):
        self.discovery = discovery_module
        self.ingested_data = {}
        
    async def ingest_all(self) -> Dict[str, Any]:
        """Run full ingestion cycle."""
        logger.info("Starting Global Data Ingestion...")
        
        tasks = []
        for name, adapter in self.discovery.adapters.items():
            if adapter.type == "knowledge_source" or "indexing" in adapter.capabilities:
                tasks.append(self._ingest_source(adapter))
                
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        success_count = 0
        for res in results:
            if isinstance(res, dict) and "name" in res:
                self.ingested_data[res["name"]] = res
                success_count += 1
                
        logger.info(f"Ingestion complete. Sources: {success_count}/{len(tasks)}")
        return {
            "count": success_count,
            "sources": list(self.ingested_data.keys())
        }
        
    async def _ingest_source(self, adapter) -> Dict[str, Any]:
        """Ingest a single source safely."""
        try:
            # Re-use the extract_knowledge method from UniversalAdapter
            data = await adapter.extract_knowledge()
            
            # Add specific parsing logic here if needed (e.g. for .json, .csv)
            # For now, we just index the metadata
            return data
        except Exception as e:
            logger.error(f"Ingestion failed for {adapter.name}: {e}")
            return {"name": adapter.name, "error": str(e)}

    def get_unified_view(self) -> Dict[str, Any]:
        """Return a unified view of all data."""
        return self.ingested_data
