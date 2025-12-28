#!/usr/bin/env python3
import sys
import logging
import subprocess
from pathlib import Path

root = Path(__file__).parent.parent
logs = root / 'logs'
logs.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
    handlers=[
        logging.FileHandler(logs / 'install_components.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def install(pkgs):
    out = []
    for p in pkgs:
        try:
            proc = subprocess.run([sys.executable, '-m', 'pip', 'install', '--use-pep517', p], capture_output=True, text=True)
            out.append({'pkg': p, 'code': proc.returncode, 'stderr_tail': proc.stderr[-300:]})
        except Exception as e:
            out.append({'pkg': p, 'error': str(e)})
    return out


def main():
    pkgs = ['pyttsx3', 'psutil']
    res = install(pkgs)
    for r in res:
        if r.get('code', 1) == 0:
            logger.info(f"installed {r['pkg']}")
        else:
            logger.warning(f"failed {r['pkg']}: {r.get('stderr_tail')} ")


if __name__ == '__main__':
    main()
