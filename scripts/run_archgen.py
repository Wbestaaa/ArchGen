#!/usr/bin/env python3
"""Repository-local launcher that works before editable installation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archgen.cli import main  # noqa: E402

raise SystemExit(main())
