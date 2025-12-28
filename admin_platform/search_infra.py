import os
import json
import threading
import time
import subprocess
import sys
from pathlib import Path
from typing import List, Dict


class SearchEngine:
    def __init__(self):
        self.index: Dict[str, List[str]] = {}
        self.omnicore_root = self._resolve_omnicore_root()
        self.external_manifest = self.omnicore_root / 'build' / 'external_index.json'
        self.index_path_file = self.omnicore_root / 'reports' / 'code_index.json'
        self.external_file_index = self._resolve_external_file_index_path()
        self._external_index_mtime: float | None = None
        self._watcher_thread = None
        self._stop_flag = threading.Event()
        # Ensure index directory exists
        self.index_path_file.parent.mkdir(parents=True, exist_ok=True)

        self.ensure_index(str(self.omnicore_root))
        self.load_index()
        self.start_auto_index(str(self.omnicore_root))

    def _resolve_omnicore_root(self) -> Path:
        env_root = os.getenv('OMNICORE_ROOT')
        if env_root:
            p = Path(env_root)
            if p.exists():
                return p
        return Path(__file__).resolve().parents[1]

    def _load_manifest(self) -> Dict:
        try:
            if self.external_manifest.exists():
                content = self.external_manifest.read_text(encoding='utf-8', errors='ignore')
                if content.strip():
                    data = json.loads(content)
                    if isinstance(data, dict):
                        return data
        except Exception:
            return {}
        return {}

    def _resolve_external_file_index_path(self) -> Path:
        env_path = os.getenv('OMNICORE_FILE_INDEX')
        if env_path:
            p = Path(env_path)
            if p.exists():
                return p
        manifest = self._load_manifest()
        file_index_path = manifest.get('file_index_path')
        if isinstance(file_index_path, str) and file_index_path:
            return Path(file_index_path)
        candidate = self.omnicore_root / 'build' / 'omnicore_search_index.json'
        if candidate.exists():
            return candidate
        drive_root_compat = Path(self.omnicore_root.drive + '\\') / 'omnicore_search_index.json'
        return drive_root_compat

    def _run_indexer(self, roots: list[str]) -> bool:
        scripts: list[Path] = []
        env_script = os.getenv('OMNICORE_INDEXER')
        if env_script:
            scripts.append(Path(env_script))
        scripts.extend(
            [
                self.omnicore_root / 'admin_platform' / 'omnicore_indexer.py',
                Path(self.omnicore_root.drive + '\\') / 'omnicore_indexer.py',
                Path('D:/omnicore_indexer.py'),
            ]
        )
        for script in scripts:
            if not script.exists():
                continue
            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        '--omnicore-root',
                        str(self.omnicore_root),
                        '--roots',
                        *roots,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=180,
                    check=False,
                )
                if proc.returncode == 0:
                    return True
            except Exception:
                continue
        return False

    def ensure_index(self, path: str, max_age_sec: int = 3600) -> bool:
        try:
            self.external_file_index = self._resolve_external_file_index_path()
            if self.index_path_file.exists():
                age = time.time() - self.index_path_file.stat().st_mtime
                if age <= max_age_sec:
                    return True
            if self.external_file_index.exists():
                return self._rebuild_from_external_index(path)
            ok = self._run_indexer([path])
            self.external_file_index = self._resolve_external_file_index_path()
            if ok and self.external_file_index.exists():
                return self._rebuild_from_external_index(path)
        except Exception:
            return False
        return False

    def load_index(self) -> Dict[str, List[str]]:
        try:
            self.external_file_index = self._resolve_external_file_index_path()
            if self.index_path_file.exists():
                content = self.index_path_file.read_text(encoding='utf-8', errors='ignore')
                if content.strip():
                    self.index = json.loads(content)
            if not self.index and self.external_file_index.exists():
                self._rebuild_from_external_index(str(self.omnicore_root))
            return self.index
        except Exception:
            self.index = {}
            return {}

    def _load_external_paths(self, path: str = 'D:/') -> List[str]:
        if not self.external_file_index.exists():
            return []
        content = self.external_file_index.read_text(encoding='utf-8', errors='ignore')
        data = json.loads(content)
        files = data.get('files', [])
        base = str(Path(path)).lower()
        paths: List[str] = []
        for entry in files:
            p = entry.get('p')
            if not isinstance(p, str):
                continue
            if p.lower().startswith(base):
                paths.append(p)
        return paths

    def _rebuild_from_external_index(self, path: str = 'D:/') -> bool:
        paths = self._load_external_paths(path)
        if not paths:
            return False
        idx: Dict[str, List[str]] = {}
        for p in paths:
            file = Path(p).name
            key_parts = [
                part
                for part in ''.join([c if c.isalnum() else ' ' for c in file.lower()]).split()
                if part
            ]
            for part in set(key_parts):
                idx.setdefault(part, []).append(str(p))
        self.index_path_file.parent.mkdir(parents=True, exist_ok=True)
        self.index_path_file.write_text(json.dumps(idx), encoding='utf-8')
        self.index = idx
        try:
            self._external_index_mtime = self.external_file_index.stat().st_mtime
        except Exception:
            self._external_index_mtime = None
        return True

    def get_index_path(self) -> str:
        return str(self.index_path_file)

    def search(self, query: str, path: str = 'D:/') -> List[str]:
        def _parts(text: str) -> List[str]:
            return [
                p
                for p in ''.join([c if c.isalnum() else ' ' for c in text.lower()]).split()
                if p
            ]

        q = query.lower()
        q_parts = _parts(q)
        if not self.index:
            self.load_index()

        results = set()

        # Use index if available
        if self.index:
            if len(q_parts) > 1:
                scoped_sets: List[set] = []
                for part in q_parts:
                    part_hits = set()
                    direct_paths = self.index.get(part)
                    if direct_paths:
                        for p in direct_paths:
                            if Path(p).is_relative_to(Path(path)) or str(Path(p)).lower().startswith(
                                str(Path(path)).lower()
                            ):
                                part_hits.add(p)
                    else:
                        for token, paths in self.index.items():
                            if part in token:
                                for p in paths:
                                    if Path(p).is_relative_to(Path(path)) or str(Path(p)).lower().startswith(
                                        str(Path(path)).lower()
                                    ):
                                        part_hits.add(p)
                    scoped_sets.append(part_hits)

                if scoped_sets:
                    results = set.intersection(*scoped_sets)
            else:
                q_token = q_parts[0] if q_parts else q
                direct_paths = self.index.get(q_token)
                if direct_paths:
                    for p in direct_paths:
                        if Path(p).is_relative_to(Path(path)) or str(Path(p)).lower().startswith(
                            str(Path(path)).lower()
                        ):
                            results.add(p)
                else:
                    for token, paths in self.index.items():
                        if q_token in token:
                            for p in paths:
                                # Filter by path scope
                                if Path(p).is_relative_to(Path(path)) or str(Path(p)).lower().startswith(
                                    str(Path(path)).lower()
                                ):
                                    results.add(p)
            if results:
                return sorted(results)

        # Fallback to walk if index empty or no results (though if index exists we should trust it)
        # Only fallback if index is genuinely empty
        if not self.index:
            res: List[str] = []
            for root, dirs, files in os.walk(path):
                for file in files:
                    if q in file.lower():
                        res.append(os.path.join(root, file))
            return res

        return sorted(results)

    def index_path(self, path: str):
        idx: Dict[str, List[str]] = {}
        skip_dirs = {
            '.git', 'node_modules', '__pycache__', 'venv', 'env', '.vscode', '.idea', 'dist', 'build',
            '$RECYCLE.BIN', 'System Volume Information', 'Program Files', 'Program Files (x86)', 'Windows'
        }

        try:
            for root, dirs, files in os.walk(path):
                # Modify dirs in-place to skip unwanted directories
                dirs[:] = [d for d in dirs if d not in skip_dirs]

                for file in files:
                    try:
                        fp = Path(root) / file
                        # Index by filename parts
                        key_parts = [
                            p
                            for p in ''.join([c if c.isalnum() else ' ' for c in file.lower()]).split()
                            if p
                        ]
                        for part in set(key_parts):
                            idx.setdefault(part, []).append(str(fp))
                    except Exception:
                        continue

            self.index_path_file.parent.mkdir(parents=True, exist_ok=True)
            self.index_path_file.write_text(json.dumps(idx), encoding='utf-8')
            self.index = idx
            return True
        except Exception as e:
            print(f"Indexing error: {e}")
            return False

    def monitor_changes(self):
        return {'running': bool(self._watcher_thread and self._watcher_thread.is_alive())}

    def start_auto_index(self, path: str = 'D:/', interval_sec: int = 300):
        if self._watcher_thread and self._watcher_thread.is_alive():
            return False
        self._stop_flag.clear()

        def _run():
            while not self._stop_flag.is_set():
                try:
                    self.external_file_index = self._resolve_external_file_index_path()
                    if self.external_file_index.exists():
                        try:
                            mtime = self.external_file_index.stat().st_mtime
                        except Exception:
                            mtime = None
                        if mtime and mtime != self._external_index_mtime:
                            self._rebuild_from_external_index(path)
                    elif not self.index:
                        self.ensure_index(path)
                    time.sleep(interval_sec)
                except Exception:
                    time.sleep(interval_sec)
            return
        t = threading.Thread(target=_run, daemon=True)
        t.start()
        self._watcher_thread = t
        return True

    def stop_auto_index(self):
        if self._watcher_thread and self._watcher_thread.is_alive():
            self._stop_flag.set()
            return True
        return False

    def rank_results(self, results: List[str], query: str) -> List[str]:
        # Simple ranking for now
        return sorted(results, key=lambda x: x.lower().count(query.lower()), reverse=True)
