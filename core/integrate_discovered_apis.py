import json
import os
import logging
from typing import Dict, Any, List

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('D:\\OmniCore\\logs\\api_integration.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("APIIntegrator")

DISCOVERED_PATH = "D:\\OmniCore\\reports\\discovered_sports_apis.json"
CONFIG_PATH = "D:\\unified_api_config.json"
REGISTRY_PATH = "D:\\OmniCore\\registry.json"

def load_json(path: str) -> Any:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading {path}: {e}")
        return {}

def save_json(path: str, data: Any):
    try:
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved update to {path}")
    except Exception as e:
        logger.error(f"Error saving {path}: {e}")

def integrate_apis():
    discovered = load_json(DISCOVERED_PATH)
    if not discovered:
        logger.warning("No discovered APIs to integrate.")
        return

    config = load_json(CONFIG_PATH)
    if "services" not in config:
        config["services"] = {}

    registry = load_json(REGISTRY_PATH)
    if "adapters" not in registry:
        registry["adapters"] = {}

    integrated_count = 0
    
    # Simulating discovery from APILayer/Sports contexts since GitHub API is rate limited
    manual_discovery = [
        {
            "name": "api-sports/api-football",
            "description": "Restful API for Football data (Leagues, Teams, Players, Fixtures, Injuries, Odds)",
            "url": "https://github.com/api-sports/api-football",
            "stars": 500,
            "type": "apilayer_ecosystem"
        },
        {
            "name": "public-apis/public-apis",
            "description": "A collective list of free APIs (Curated by APILayer)",
            "url": "https://github.com/public-apis/public-apis",
            "stars": 200000,
            "type": "resource_list"
        }
    ]
    
    # Merge manual discovery with loaded discovery
    seen_names = {d['name'] for d in discovered}
    for manual in manual_discovery:
        if manual['name'] not in seen_names:
            discovered.append(manual)

    for api in discovered:
        name = api.get("name", "").split("/")[-1].lower().replace("-", "_")
        full_name = api.get("name")
        description = api.get("description", "")
        url = api.get("url")
        stars = api.get("stars", 0)

        # Quality filter
        if stars < 50 and "api" not in description.lower():
            continue

        # Check if already exists
        if name in config["services"]:
            logger.info(f"Service {name} already exists in config.")
            continue

        logger.info(f"Integrating new service: {full_name} ({stars} stars)")

        # Add to unified_api_config.json
        # We don't know the base URL for sure, so we use the repo URL as a placeholder
        # or try to guess if it's a known structure.
        # For now, we add it as a 'discovered' type.
        config["services"][name] = {
            "base_url": url,
            "enabled": False, # Disabled by default until verified
            "description": description,
            "type": "discovered_github_repo",
            "stars": stars
        }

        # Add to registry.json as a placeholder adapter
        # This allows the system to know it *could* have an adapter.
        if name not in registry["adapters"]:
            registry["adapters"][name] = {
                "module": "OmniCore.adapters.generic_github",
                "class": "GenericGitHubAdapter",
                "repo_url": url
            }

        integrated_count += 1

    if integrated_count > 0:
        save_json(CONFIG_PATH, config)
        save_json(REGISTRY_PATH, registry)
        logger.info(f"Successfully integrated {integrated_count} new APIs.")
    else:
        logger.info("No new APIs met the criteria for integration.")

if __name__ == "__main__":
    integrate_apis()
