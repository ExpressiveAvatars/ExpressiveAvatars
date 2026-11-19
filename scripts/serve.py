#!/usr/bin/env python3
"""Serve the local page for footage check, prompt review, and video generation."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expressive_avatars.config import Settings
from expressive_avatars.web import create_app


def main() -> None:
    settings = Settings.from_env()
    app = create_app(settings)
    print(f"Open http://127.0.0.1:{settings.port}")
    app.run(host="127.0.0.1", port=settings.port, debug=False)


if __name__ == "__main__":
    main()
