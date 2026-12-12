"""FastAPI backend entry point for RouteWise AI.

Run locally:
    uvicorn main:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from routewise.api.routes import create_app

app = create_app()


if __name__ == "__main__":
    import uvicorn

    from routewise.config import get_settings

    settings = get_settings()
    uvicorn.run("main:app", host=settings.api_host, port=settings.api_port, reload=False)
