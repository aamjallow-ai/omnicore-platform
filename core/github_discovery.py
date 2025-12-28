import sys
import os
import json
import logging
from typing import List, Dict, Any

# Add root to path to import UnifiedAPIClient
sys.path.append("D:\\")
try:
    from unified_api_client import UnifiedAPIClient
except ImportError:
    # Fallback if running from a different cwd
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from unified_api_client import UnifiedAPIClient

# Ensure logs dir exists
os.makedirs("D:\\OmniCore\\logs", exist_ok=True)
os.makedirs("D:\\OmniCore\\reports", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('D:\\OmniCore\\logs\\github_discovery.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("GitHubDiscovery")

class GitHubSportsDiscovery:
    def __init__(self):
        self.client = UnifiedAPIClient()
        self.discovered_apis = []

    def verify_auth(self) -> bool:
        """Verify GitHub authentication works."""
        logger.info("Verifying GitHub authentication...")
        resp = self.client._make_request("github", "/user")
        if resp.success:
            logger.info(f"Authenticated successfully as: {resp.data.get('login')}")
            return True
        else:
            logger.error(f"Authentication failed: {resp.error} (Status: {resp.status_code})")
            return False

    def search_repositories(self, queries: List[str]):
        """Search GitHub for repositories matching queries."""
        for query in queries:
            logger.info(f"Searching for: {query}")
            # Search repositories
            params = {
                "q": query,
                "sort": "stars",
                "order": "desc",
                "per_page": 10
            }
            resp = self.client._make_request("github", "/search/repositories", params=params)
            
            if resp.success:
                items = resp.data.get("items", [])
                logger.info(f"Found {len(items)} repositories for '{query}'.")
                for item in items:
                    self._process_repo(item)
            else:
                logger.error(f"Search failed for '{query}': {resp.error}")

    def _process_repo(self, repo: Dict[str, Any]):
        """Process a repository to see if it's a candidate."""
        name = repo.get("full_name")
        # Check if already added
        if any(d['name'] == name for d in self.discovered_apis):
            return

        api_info = {
            "name": name,
            "description": repo.get("description"),
            "url": repo.get("html_url"),
            "stars": repo.get("stargazers_count"),
            "language": repo.get("language"),
            "topics": repo.get("topics", []),
            "clone_url": repo.get("clone_url")
        }
        
        # Simple heuristic: is it likely an API wrapper or data source?
        desc = (api_info['description'] or "").lower()
        if "api" in desc or "data" in desc or "stats" in desc:
            self.discovered_apis.append(api_info)
            logger.info(f"Candidate found: {name} ({api_info['stars']} stars)")

    def save_report(self):
        """Save discovered APIs to a report."""
        report_path = "D:\\OmniCore\\reports\\discovered_sports_apis.json"
        with open(report_path, "w") as f:
            json.dump(self.discovered_apis, f, indent=2)
        logger.info(f"Report saved to {report_path}. Found {len(self.discovered_apis)} APIs.")

    def run(self):
        if not self.verify_auth():
            logger.warning("Proceeding without auth (rate limits will be strict)...")
        
        queries = [
            "user:apilayer topic:sports",
            "user:apilayer football",
            "user:apilayer soccer",
            "topic:sports-api",
            "football api",
            "soccer data api",
            "basketball api",
            "cricket api"
        ]
        
        self.search_repositories(queries)
        self.save_report()

if __name__ == "__main__":
    discovery = GitHubSportsDiscovery()
    discovery.run()
