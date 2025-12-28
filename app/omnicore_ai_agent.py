"""
Omnicore AI Agent Adapter for admin prompt.
Provides a simple process(text) API used by the FastAPI admin endpoint.
If the text looks like a football task (prediction/report), routes to Omnicore.
Otherwise, raises to allow fallback to an LLM provider (e.g., Ollama).
"""

import re
from datetime import datetime
from typing import Any, Dict

# Prefer OmniCore from portable drive if available, then fall back to local core
Omnicore = None  # type: ignore
try:
    import os
    import sys
    PORTABLE_OMNICORE_ROOT = os.environ.get("PORTABLE_OMNICORE_ROOT", "D:/AI-PortableDrive/OmniCore").replace("\\", "/")
    if PORTABLE_OMNICORE_ROOT and os.path.isdir(PORTABLE_OMNICORE_ROOT):
        if PORTABLE_OMNICORE_ROOT not in sys.path:
            sys.path.insert(0, PORTABLE_OMNICORE_ROOT)
    from OmniCore.core.omnicore import Omnicore  # type: ignore
except Exception:
    try:
        # Fallback to local repo core
        from OmniCore.core.omnicore import Omnicore  # type: ignore
    except Exception:
        Omnicore = None  # type: ignore


class OmniAgentWrapper:
    def __init__(self):
        cfg = {
            "config_path": "models/configs/workspace_config.yaml",
            "data_sources": {},
        }
        self.core = Omnicore(cfg) if Omnicore else None

    def process(self, text: str) -> Dict[str, Any]:
        if not self.core:
            raise RuntimeError("Omnicore not available")
        t = text.strip()
        # Predict intent: "TeamA vs TeamB" or "between TeamA and TeamB"
        m = re.search(r"(.+?)\s+(?:vs|VS|v\.|versus|between)\s+(.+)", t)
        if m:
            team1 = m.group(1).strip()
            team2 = m.group(2).strip()
            pred = self.core.unified_predict(team1, team2)
            return {"response": pred, "task": "match_prediction", "ts": datetime.now().isoformat()}

        # Report intent: "report for <player>" or "analyze <player>"
        m2 = re.search(r"(?:report for|analyze)\s+([A-Za-z\-\s']{2,})", t, re.IGNORECASE)
        if m2:
            player = m2.group(1).strip()
            rep = self.core.generate_comprehensive_report(player)
            return {"response": rep, "task": "player_report", "ts": datetime.now().isoformat()}

        # Health/status intent
        if re.search(r"health|status|system", t, re.IGNORECASE):
            hs = self.core.get_health_status()
            return {"response": hs, "task": "system_health", "ts": datetime.now().isoformat()}

        # No routing rule; let caller fallback to LLM
        raise RuntimeError("No Omnicore handler matched prompt")


# Export a ready-to-use agent instance
ai_agent = OmniAgentWrapper()
