"""
evaluate the experiment
"""

import argparse
import importlib.util
import sys
from datetime import datetime
from pathlib import Path

from loguru import logger

import qec.registry as registry
from qec import AutoCompiler


def safe_name(key: str) -> str:
    """
    replace '/' and '\\'
    """
    return key.replace("/", ":").replace("\\", ":").split(":")[-1]


def main():
    """
    main function
    """
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--codes",
        type=Path,
        required=True,
        help="Path to codes.py",
    )

    ap.add_argument(
        "--list",
        action="store_true",
        help="List available codes and exit",
    )

    ap.add_argument(
        "--all",
        action="store_true",
        help="Run all codes",
    )

    ap.add_argument(
        "--which",
        help="Run only this code (full key or short func name)",
    )

    args = ap.parse_args()

    codes_py = args.codes.resolve()

    # import the codes.py
    spec = importlib.util.spec_from_file_location(
        "qecc_codes", codes_py
    )
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(codes_py.parent))
    spec.loader.exec_module(mod)  # type: ignore

    # After import, registry should be filled
    reg = registry.REGISTRY
    print(reg)
    logger.info(f"success import following codes: {reg}")
    if not reg:
        sys.exit(
            "No codes registered. Use @register on your factories."
        )

    keys = sorted(reg.keys())
    if args.list:
        print("\n".join(keys))
        return

    if args.all:
        run_keys = keys
    elif args.which:
        # allow either full key or just the last part
        run_keys = [
            k
            for k in keys
            if k == args.which or k.split("/")[-1] == args.which
        ]
        if not run_keys:
            sys.exit(f"No match for {args.which}. Available: {keys}")
    else:
        sys.exit("Nothing to do. Use --all, --which, or --list.")

    for key in run_keys:
        qecc = reg[key]()  # call the factory
        compiler = AutoCompiler(qecc)
        result = compiler.compile_all()

        out = codes_py.parent / f"{safe_name(key)}_result.json"
        out.write_text(result.to_json(), encoding="utf8")
        print(f"Wrote {out}")


if __name__ == "__main__":
    logger.remove()
    logger.add(sink=f"logs/{datetime.now()}.log", level="DEBUG")
    main()
