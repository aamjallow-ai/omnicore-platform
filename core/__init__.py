# Core OmniCore initialization for FootballAIPro
from pathlib import Path
import sys

# Add path if needed
football_root = Path(__file__).parent.parent.absolute()
if str(football_root) not in sys.path:
    sys.path.insert(0, str(football_root))

from core.omnicore import Omnicore
