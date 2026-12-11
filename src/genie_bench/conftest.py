"""Put this folder on sys.path so the flat modules import under pytest.

The folder is intentionally self-contained (a colleague copies it out of the repo), so its
modules import each other by bare name (``from bank import ...``). This conftest makes that
work during collection without installing anything.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
