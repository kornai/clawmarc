"""Put the flat reference implementation directory on ``sys.path``.

Shared by ``_ref`` and mintkit's own copies of the producer modules, which
import ``libangel_card`` and ``content_policy`` from the reference directory.
"""

import sys
from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "reference"
if not REFERENCE_DIR.is_dir():
    REFERENCE_DIR = REFERENCE_DIR.with_name("clawmarc_reference")
if str(REFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(REFERENCE_DIR))
