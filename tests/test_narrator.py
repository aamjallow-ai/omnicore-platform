import unittest
import sys
from pathlib import Path

# Add project root
root = Path(__file__).parent.parent
sys.path.insert(0, str(root))

from adapters.ollama import OllamaAdapter
from synthetic_intelligence.predictors.narrator import advanced_predict_match

class MockEnsemble:
    def predict(self, home, away):
        return {
            "prediction": {
                "class_probabilities": {"home_win": 0.6, "draw": 0.2, "away_win": 0.2}
            },
            "certainty": 0.8,
            "prob_home_win": 0.6,
            "prob_draw": 0.2,
            "prob_away_win": 0.2
        }

class TestNarrator(unittest.TestCase):
    def test_narrator_without_llm(self):
        ensemble = MockEnsemble()
        result = advanced_predict_match(ensemble, None, "TeamA", "TeamB", None)
        self.assertEqual(result["status"], "success")
        self.assertIn("Match TeamA vs TeamB", result["narrative"])
        self.assertEqual(result["recommendation"], "bet")

    def test_ollama_adapter_noop(self):
        # Default adapter without env vars should be noop
        adapter = OllamaAdapter()
        res = adapter.generate("test")
        self.assertEqual(res["status"], "noop")

    def test_narrator_with_noop_llm(self):
        ensemble = MockEnsemble()
        adapter = OllamaAdapter()
        result = advanced_predict_match(ensemble, None, "TeamA", "TeamB", adapter)
        self.assertEqual(result["status"], "success")
        # Should fallback to base summary
        self.assertIn("Match TeamA vs TeamB", result["narrative"])

if __name__ == '__main__':
    unittest.main()
