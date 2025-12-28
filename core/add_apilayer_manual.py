import json
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ForceIntegrator")

CONFIG_PATH = "D:\\unified_api_config.json"
REGISTRY_PATH = "D:\\OmniCore\\registry.json"

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def save_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

def run():
    config = load_json(CONFIG_PATH)
    registry = load_json(REGISTRY_PATH)
    
    apis_to_add = [
        {
            "key": "api_football",
            "data": {
                "base_url": "https://v3.football.api-sports.io",
                "enabled": True, # Enabling for testing
                "description": "API-Sports Football API (Primary Provider)",
                "type": "apilayer_partner",
                "authentication": {
                    "type": "header",
                    "header": "x-apisports-key",
                    "api_key_env": "SPORTS_AI_API_KEY" # Reusing this key or we need a new one
                }
            }
        },
        {
            "key": "apilayer_marketstack",
            "data": {
                "base_url": "http://api.marketstack.com/v1",
                "enabled": False,
                "description": "Real-time, intraday & historical market data (APILayer)",
                "type": "apilayer_product"
            }
        }
    ]
    
    count = 0
    for api in apis_to_add:
        key = api['key']
        if key not in config['services']:
            logger.info(f"Adding {key}")
            config['services'][key] = api['data']
            
            # Add to registry
            if key not in registry['adapters']:
                registry['adapters'][key] = {
                    "module": "OmniCore.adapters.generic_github", # Using generic for now
                    "class": "GenericGitHubAdapter"
                }
            count += 1
        else:
            logger.info(f"{key} already exists")
            
    if count > 0:
        save_json(CONFIG_PATH, config)
        save_json(REGISTRY_PATH, registry)
        logger.info(f"Added {count} services.")
    else:
        logger.info("No services added.")

if __name__ == "__main__":
    run()
