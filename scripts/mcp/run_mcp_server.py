from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ppuzik.mcp_server import create_ppuzik_mcp  # noqa: E402
from ppuzik.predictor import Predictor  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ppuzik MCP server (stdio by default).")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint_best.pt")
    parser.add_argument("--thresholds", default=None, help="Optional calibration thresholds.json")
    parser.add_argument("--ood-thresholds", default=None, help="Optional ood_thresholds.json")
    parser.add_argument("--device", default=os.environ.get("PPUZIK_DEVICE", "auto"))
    parser.add_argument(
        "--transport",
        default="stdio",
        choices=["stdio", "sse", "streamable-http"],
        help="MCP transport (default: stdio).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    predictor = Predictor(
        checkpoint_path=args.checkpoint,
        device=args.device,
        calibration_thresholds_path=args.thresholds,
        ood_thresholds_path=args.ood_thresholds,
    )
    mcp = create_ppuzik_mcp(predictor=predictor)
    mcp.run(transport=str(args.transport))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

