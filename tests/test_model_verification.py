import unittest
from OmniCore.integration.global_manager import GlobalIntegrationManager


class TestModelVerification(unittest.TestCase):
    def test_models_section_present(self):
        gm = GlobalIntegrationManager()
        ver = gm.verify_all()
        self.assertIn('models', ver)
        models = ver['models']
        self.assertIn('onnx', models)
        self.assertIn('torch', models)
        self.assertIn('skipped', models)


if __name__ == '__main__':
    unittest.main()

