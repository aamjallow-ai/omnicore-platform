import unittest
import sys
import os
from pathlib import Path

# Add project root
root = Path(__file__).parent.parent
sys.path.insert(0, str(root))

from core.omnicore import Omnicore
from core.config import load_default_config

class TestCoreIntegration(unittest.TestCase):
    def setUp(self):
        # Ensure we have a mock config if needed
        self.config = load_default_config()
        
    def test_omnicore_initialization(self):
        core = Omnicore(self.config)
        self.assertIsNotNone(core)
        self.assertIsNotNone(core.hybrid_ensemble)
        
    def test_unified_predict_fallback(self):
        # Test prediction logic (likely fallback since no real models loaded)
        core = Omnicore(self.config)
        result = core.unified_predict("TeamA", "TeamB")
        # The result might be a success (flat dict) or fallback (nested prediction)
        # We check for common keys or specific structure
        if "prediction" in result:
             self.assertIn("confidence", result)
        else:
             self.assertIn("prob_home_win", result)
             self.assertIn("certainty", result)

if __name__ == '__main__':
    unittest.main()
