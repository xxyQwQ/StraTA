"""
Entrypoint for the AlfWorld agent environment.
"""

import argparse
import uvicorn


def launch():
    """entrypoint for `alfworld` command"""

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    uvicorn.run(
        "agentenv_alfworld:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
    )
