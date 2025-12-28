import unittest
import sys
from pathlib import Path

# Add project root
root = Path(__file__).parent.parent
sys.path.insert(0, str(root))

from src.agent import FootballAIAgent

class TestAgentIntegration(unittest.TestCase):
    def test_agent_initialization(self):
        agent = FootballAIAgent()
        self.assertIsNotNone(agent.ai)
        
    def test_agent_predict_match(self):
        agent = FootballAIAgent()
        # This will call ai.generate which calls OllamaAdapter.generate
        # Since we haven't configured OLLAMA env vars, it should return a placeholder
        # but NOT crash.
        result = agent.predict_match("TeamA", "TeamB")
        self.assertIn("prediction", result)
        self.assertIn("confidence", result)
        self.assertEqual(result["teams"]["team1"], "TeamA")

if __name__ == '__main__':
    unittest.main()
