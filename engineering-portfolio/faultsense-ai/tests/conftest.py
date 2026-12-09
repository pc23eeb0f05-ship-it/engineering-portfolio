from pathlib import Path
import sys

# Ensure the repository root is importable when pytest is invoked as a standalone executable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
