import unittest
from OmniCore.integration.global_manager import GlobalIntegrationManager
from OmniCore.brains import BrainsIntegrationManager


class TestMonitorAlerts(unittest.TestCase):
    def test_global_manager_alerts(self):
        gm = GlobalIntegrationManager()
        snap = gm.monitor()
        self.assertIn('alerts', snap)
        self.assertIn('thresholds', snap['alerts'])
        self.assertIn('cpu_value', snap['alerts']['thresholds'])
        self.assertIn('mem_free', snap['alerts']['thresholds'])

    def test_brains_alerts(self):
        bm = BrainsIntegrationManager()
        snap = bm.monitor_snapshot()
        self.assertIn('alerts', snap)
        self.assertIn('thresholds', snap['alerts'])
        self.assertIn('cpu_value', snap['alerts']['thresholds'])
        self.assertIn('mem_free', snap['alerts']['thresholds'])


if __name__ == '__main__':
    unittest.main()

