import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path


def _resolve_omnicore_root() -> Path:
    env_root = os.getenv('OMNICORE_ROOT')
    if env_root:
        p = Path(env_root)
        if p.exists():
            return p
    return Path(__file__).resolve().parents[1]


def _default_roots(omnicore_root: Path) -> list[str]:
    env_roots = os.getenv('OMNICORE_INDEX_ROOTS')
    if env_roots:
        parts = [p.strip() for p in env_roots.split(';') if p.strip()]
        existing = [p for p in parts if Path(p).exists()]
        if existing:
            return existing
    return [str(omnicore_root)]


def _should_write_drive_root_compat(omnicore_root: Path) -> bool:
    flag = os.getenv('OMNICORE_COMPAT_WRITE_DRIVE_ROOT')
    if flag is not None:
        return flag.strip().lower() in {'1', 'true', 'yes', 'on'}
    drive_root = Path(omnicore_root.drive + '\\')
    return drive_root.exists()


class OmniCoreIndexer:
    def __init__(
        self,
        *,
        roots: list[str],
        out_file_index_path: Path,
        out_external_index_path: Path,
        out_external_audit_path: Path,
        log_file_path: Path,
        write_drive_root_compat: bool,
    ):
        self.roots = roots
        self.out_file_index_path = out_file_index_path
        self.out_external_index_path = out_external_index_path
        self.out_external_audit_path = out_external_audit_path
        self.log_file_path = log_file_path
        self.write_drive_root_compat = write_drive_root_compat

        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[logging.StreamHandler(), logging.FileHandler(str(log_file_path), mode='w')],
        )
        self.logger = logging.getLogger('OmniCoreIndexer')

        self.index: dict = {
            'metadata': {'last_updated': 0, 'total_files': 0, 'total_size_mb': 0},
            'files': [],
        }
        self.files_count = 0
        self.total_size = 0

        self.ignore_dirs = {
            '.git',
            '.svn',
            '.hg',
            '.idea',
            '.vscode',
            '__pycache__',
            'node_modules',
            'venv',
            '.venv',
            'env',
            'site-packages',
            'dist',
            'build',
            'bin',
            'obj',
            'tmp',
            'temp',
            'logs',
            'coverage',
            '.next',
            '.nuxt',
            'target',
            'vendor',
            'Program Files',
            'Program Files (x86)',
            'Windows',
            '$RECYCLE.BIN',
            'System Volume Information',
        }
        self.include_extensions = {
            '.py',
            '.js',
            '.ts',
            '.jsx',
            '.tsx',
            '.java',
            '.c',
            '.cpp',
            '.h',
            '.cs',
            '.go',
            '.rs',
            '.php',
            '.rb',
            '.lua',
            '.html',
            '.css',
            '.scss',
            '.json',
            '.xml',
            '.yaml',
            '.yml',
            '.ini',
            '.conf',
            '.env',
            '.toml',
            '.sql',
            '.md',
            '.txt',
            '.rst',
        }

    def scan_directory(self, root_path: str):
        self.logger.info(f'Scanning root: {root_path}')
        try:
            for root, dirs, files in os.walk(root_path):
                if root.lower().count('\\admin_backups\\') >= 3:
                    dirs[:] = []
                    continue

                dirs[:] = [d for d in dirs if d not in self.ignore_dirs and not d.startswith('.')]
                for file in files:
                    ext = os.path.splitext(file)[1].lower()
                    if ext not in self.include_extensions:
                        continue
                    full_path = os.path.join(root, file)
                    try:
                        if len(full_path) >= 245:
                            continue
                        stats = os.stat(full_path)
                        self.index['files'].append(
                            {
                                'n': file,
                                'p': full_path,
                                's': stats.st_size,
                                'm': stats.st_mtime,
                                'e': ext,
                            }
                        )
                        self.files_count += 1
                        self.total_size += stats.st_size
                        if self.files_count % 10000 == 0:
                            self.logger.info(f'Indexed {self.files_count} files...')
                    except Exception as e:
                        self.logger.warning(f'Error accessing {full_path}: {e}')
        except Exception as e:
            self.logger.error(f'Failed to walk {root_path}: {e}')

    def _write_external_index_files(self):
        self.out_external_index_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_external_audit_path.parent.mkdir(parents=True, exist_ok=True)

        meta = self.index.get('metadata', {})
        external_index = {
            'roots': [r.rstrip('\\') for r in self.roots],
            'files': [],
            'dependencies': {},
            'file_index_path': str(self.out_file_index_path),
            'code_index_path': str(_resolve_omnicore_root() / 'reports' / 'code_index.json'),
            'last_updated': meta.get('last_updated'),
            'files_total': meta.get('total_files'),
            'total_size_mb': meta.get('total_size_mb'),
        }
        self.out_external_index_path.write_text(
            json.dumps(external_index, ensure_ascii=False, indent=2),
            encoding='utf-8',
        )

        audit = {
            'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'counts': {
                'files_total': int(meta.get('total_files', 0) or 0),
                'code': 0,
                'config': 0,
                'docs': 0,
            },
        }
        self.out_external_audit_path.write_text(
            json.dumps(audit, ensure_ascii=False, indent=2),
            encoding='utf-8',
        )

    def save_index(self):
        self.logger.info('Saving index...')
        self.index['metadata']['last_updated'] = time.time()
        self.index['metadata']['total_files'] = self.files_count
        self.index['metadata']['total_size_mb'] = self.total_size / (1024 * 1024)

        self.out_file_index_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_file_index_path.write_text(
            json.dumps(self.index, ensure_ascii=False),
            encoding='utf-8',
        )

        if self.write_drive_root_compat:
            drive_root_path = Path(Path(self.out_file_index_path).drive + '\\') / 'omnicore_search_index.json'
            try:
                drive_root_path.write_text(
                    json.dumps(self.index, ensure_ascii=False),
                    encoding='utf-8',
                )
            except Exception:
                pass

        self._write_external_index_files()
        self.logger.info(
            f'Index saved to {self.out_file_index_path}. Total files: {self.files_count}'
        )

    def run(self) -> bool:
        start_time = time.time()
        existing_roots = [r for r in self.roots if Path(r).exists()]
        for root in existing_roots:
            self.scan_directory(root)
        duration = time.time() - start_time
        self.logger.info(f'Indexing completed in {duration:.2f} seconds.')
        self.save_index()
        return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument('--roots', nargs='*', default=None)
    parser.add_argument('--omnicore-root', default=None)
    args = parser.parse_args(argv)

    omnicore_root = Path(args.omnicore_root) if args.omnicore_root else _resolve_omnicore_root()
    roots = args.roots if args.roots else _default_roots(omnicore_root)

    build_dir = omnicore_root / 'build'
    logs_dir = omnicore_root / 'logs'
    idx = OmniCoreIndexer(
        roots=roots,
        out_file_index_path=build_dir / 'omnicore_search_index.json',
        out_external_index_path=build_dir / 'external_index.json',
        out_external_audit_path=logs_dir / 'external_index_audit.json',
        log_file_path=logs_dir / 'omnicore_indexing.log',
        write_drive_root_compat=_should_write_drive_root_compat(omnicore_root),
    )
    ok = idx.run()
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
