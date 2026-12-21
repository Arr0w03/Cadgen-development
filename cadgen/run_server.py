"""
run_server.py
====================================================================
Launch the cadgen server without caring where it was invoked from.

`python -m cadgen.server` only works with the project directory as the
working directory. This resolves the package root from its own file
location instead, so the launcher can start it from anywhere.

    python file_conversion/cadgen/run_server.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cadgen.server import main  # noqa: E402

if __name__ == "__main__":
    main()
