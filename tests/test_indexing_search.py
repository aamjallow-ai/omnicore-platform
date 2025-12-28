import json
import subprocess
import sys
import unittest
from pathlib import Path


class TestIndexingSearch(unittest.TestCase):
    def test_indexer_outputs_and_search(self):
        omnicore_root = Path(r'D:\OmniCore')
        admin_platform = omnicore_root / 'admin_platform'
        indexer = admin_platform / 'omnicore_indexer.py'
        self.assertTrue(indexer.exists())

        proc = subprocess.run(
            [
                sys.executable,
                str(indexer),
                '--roots',
                str(admin_platform),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr[-2000:])

        manifest = omnicore_root / 'build' / 'external_index.json'
        file_index = omnicore_root / 'build' / 'omnicore_search_index.json'
        self.assertTrue(manifest.exists())
        self.assertTrue(file_index.exists())

        data = json.loads(manifest.read_text(encoding='utf-8') or '{}')
        self.assertTrue(isinstance(data.get('file_index_path'), str))
        self.assertTrue(Path(data.get('file_index_path')).exists())

        sys.path.insert(0, str(omnicore_root))
        from admin_platform.search_infra import SearchEngine

        se = SearchEngine()
        ok = se.ensure_index(str(admin_platform))
        self.assertTrue(ok)
        hits = se.search('search_infra', str(omnicore_root))
        self.assertIn(str(admin_platform / 'search_infra.py'), hits)

    def test_compat_indexer_delegates(self):
        compat_indexer = Path(r'D:\omnicore_indexer.py')
        if not compat_indexer.exists():
            self.skipTest('compat indexer not present at D:\\omnicore_indexer.py')

        proc = subprocess.run(
            [
                sys.executable,
                str(compat_indexer),
                '--omnicore-root',
                r'D:\OmniCore',
                '--roots',
                r'D:\OmniCore\admin_platform',
            ],
            capture_output=True,
            text=True,
            timeout=240,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr[-2000:])

        manifest = Path(r'D:\OmniCore\build\external_index.json')
        file_index = Path(r'D:\OmniCore\build\omnicore_search_index.json')
        self.assertTrue(manifest.exists())
        self.assertTrue(file_index.exists())


if __name__ == '__main__':
    unittest.main()
