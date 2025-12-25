from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ppuzik.api import create_app  # noqa: E402
from ppuzik.predictor import Predictor  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ppuzik inference API (FastAPI).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint_best.pt")
    parser.add_argument("--thresholds", default=None, help="Optional calibration thresholds.json")
    parser.add_argument("--ood-thresholds", default=None, help="Optional ood_thresholds.json")
    parser.add_argument("--device", default=os.environ.get("PPUZIK_DEVICE", "auto"))
    parser.add_argument("--token", default=os.environ.get("PPUZIK_API_TOKEN"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    predictor = Predictor(
        checkpoint_path=args.checkpoint,
        device=args.device,
        calibration_thresholds_path=args.thresholds,
        ood_thresholds_path=args.ood_thresholds,
    )
    app = create_app(predictor=predictor, api_token=args.token)
    uvicorn.run(app, host=str(args.host), port=int(args.port), log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

