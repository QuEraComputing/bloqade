"""Run one local hackathon server, with two simulation workers."""

import argparse
from pathlib import Path

from waitress import serve

from .web import create_app
from .checks import examples

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8731)
parser.add_argument("--database", type=Path, default=Path("leaderboard.sqlite3"))
args = parser.parse_args()
folder = Path(__file__).resolve().parents[1] / "examples"
examples(folder)
app = create_app(args.database.resolve(), folder)
print(f"Leaderboard at http://{args.host}:{args.port}", flush=True)
serve(app, host=args.host, port=args.port, max_request_body_size=6 * 1024 * 1024)
