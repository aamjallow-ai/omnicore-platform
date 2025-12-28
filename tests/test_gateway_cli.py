import json
import subprocess
import sys
import unittest


class TestGatewayCLI(unittest.TestCase):
    def test_system_health(self):
        proc = subprocess.run(
            [
                sys.executable,
                r'd:\OmniCore\adapters\gateway.py',
                'call', '--adapter', 'system', '--action', 'health'
            ],
            capture_output=True,
            text=True
        )
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout.strip() or '{}')
        self.assertTrue(data.get('success'))

    def test_reasoning_cli(self):
        proc = subprocess.run(
            [
                sys.executable,
                r'd:\OmniCore\brains\gateway.py',
                'reason', '--prompt', 'What is 2+2?'
            ],
            capture_output=True,
            text=True
        )
        self.assertEqual(proc.returncode, 0)
        out = json.loads(proc.stdout.strip() or '{}')
        self.assertEqual(out.get('outcome', {}).get('answer'), 4)


if __name__ == '__main__':
    unittest.main()
