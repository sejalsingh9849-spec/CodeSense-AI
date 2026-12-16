"""Run the CodeSense AI web app:  python -m codesense"""
from __future__ import annotations

import argparse
import os
import uvicorn


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    parser = argparse.ArgumentParser(description="CodeSense AI — Local Semantic Code Search")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()
    print(f"\n  CodeSense AI running at http://{args.host}:{args.port}\n")
    uvicorn.run("codesense.api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
