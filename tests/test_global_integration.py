import unittest
from OmniCore.integration.global_manager import GlobalIntegrationManager
from OmniCore.brains import BrainsTTSEngine, BrainsEmbeddingEngine, BrainsReasoningEngine, BrainsToolsEngine
from pathlib import Path


class TestGlobalIntegration(unittest.TestCase):
    def test_brains_engines(self):
        tts = BrainsTTSEngine()
        out = Path('D:/OmniCore/logs/tts_cli_test.wav')
        ok = tts.speak_to_file('test', out)
        self.assertTrue(ok)
        self.assertTrue(out.exists())
        self.assertGreater(out.stat().st_size, 0)

        emb = BrainsEmbeddingEngine().embed('abc')
        self.assertEqual(len(emb), 128)
        self.assertTrue(any(v != 0.0 for v in emb))

        res = BrainsReasoningEngine().solve('What is 2+2?')
        self.assertEqual(res['outcome']['answer'], 4)

        tools = BrainsToolsEngine()
        self.assertTrue(len(tools.summarize('x'*200)) <= 143)
        self.assertEqual(tools.word_count('a b c'), 3)

    def test_global_manager(self):
        gm = GlobalIntegrationManager()
        s = gm.integrate()
        self.assertIn('audit', s)
        self.assertIn('verify', s)
        self.assertEqual(s.get('status'), 'operational')


if __name__ == '__main__':
    unittest.main()
