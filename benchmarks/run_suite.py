"""Run all 14 CLI benchmark scenarios with the package installed or PYTHONPATH=src."""

import sys

from agent_eval_harness.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["benchmark", *sys.argv[1:]]))
