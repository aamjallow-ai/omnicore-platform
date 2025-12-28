import json
import unittest
import importlib
from pathlib import Path


class TestAdapters(unittest.TestCase):
    def test_registry(self):
        reg = json.loads(Path('d:/OmniCore/registry.json').read_text())
        self.assertIn('engines', reg)
        self.assertIn('adapters', reg)
        self.assertIn('system', reg['adapters'])

    def test_system_adapter(self):
        m = importlib.import_module('OmniCore.adapters.system')
        adapter = getattr(m, 'SystemAdapter')()
        res = adapter.process_task({'action': 'health'})
        self.assertTrue(res.get('success'))

        # Backup and DB checks
        bres = adapter.process_task({'action': 'backup', 'target': 'd:/OmniCore/logs'})
        self.assertTrue(bres.get('success'))
        self.assertTrue(Path(bres.get('backup')).exists())

        dres = adapter.process_task({'action': 'db_check'})
        # DB may not exist in this environment; accept either success with tables or a 'db_not_found'
        self.assertTrue(dres.get('success') or dres.get('error') == 'db_not_found')

    def test_football_adapter(self):
        m = importlib.import_module('OmniCore.adapters.football')
        adapter = getattr(m, 'FootballAdapter')()
        res = adapter.process_task({'action': 'status'})
        self.assertTrue(res.get('success'))

        fres = adapter.process_task({'action': 'db_check'})
        self.assertTrue(fres.get('success') or fres.get('error') == 'db_not_found')

    def test_gateways(self):
        # basic import
        m = importlib.import_module('OmniCore.adapters.gateway')
        self.assertTrue(hasattr(m, 'main'))


if __name__ == '__main__':
    unittest.main()
