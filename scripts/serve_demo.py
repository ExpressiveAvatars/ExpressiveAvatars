#!/usr/bin/env python3
"""Serve the Railway-ready ExpressiveAvatars demo."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expressive_avatars.demo import create_demo_app


def main() -> None:
    app = create_demo_app()
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"ExpressiveAvatars demo → http://{host}:{port}")
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
