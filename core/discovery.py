import os
import logging
import asyncio
from pathlib import Path
from typing import Dict, List
from OmniCore.adapters.universal import UniversalAdapter

logger = logging.getLogger("SystemDiscovery")

class SystemDiscovery:
    """
    Discovery module to scan the drive, identify systems, 
    and wrap them in Universal Adapters.
    """
    
    def __init__(self, root_path: str = "D:/"):
        self.root_path = Path(root_path)
        self.adapters: Dict[str, UniversalAdapter] = {}
        self.ignored_dirs = [
            "$RECYCLE.BIN", "System Volume Information", 
            "OmniCore", # Self-reference
            "pagefile.sys", "swapfile.sys"
        ]
        
    def scan(self) -> Dict[str, UniversalAdapter]:
        """Scan the root path for top-level systems."""
        logger.info(f"Starting system discovery in {self.root_path}...")
        
        try:
            for item in self.root_path.iterdir():
                if item.is_dir() and item.name not in self.ignored_dirs:
                    if not item.name.startswith("."): # Ignore hidden folders
                        logger.info(f"Discovered potential system: {item.name}")
                        adapter = UniversalAdapter(str(item))
                        self.adapters[item.name] = adapter
        except Exception as e:
            logger.error(f"Error during discovery scan: {e}")
            
        logger.info(f"Discovery complete. Found {len(self.adapters)} systems.")
        return self.adapters

    async def activate_all(self):
        """Attempt to activate or index all discovered systems."""
        results = {}
        for name, adapter in self.adapters.items():
            try:
                result = await adapter.activate()
                results[name] = result
            except Exception as e:
                logger.error(f"Error activating {name}: {e}")
                results[name] = "error"
        return results

    def get_system_health(self) -> Dict[str, str]:
        """Get health status of all discovered systems."""
        return {name: adapter.get_status() for name, adapter in self.adapters.items()}
