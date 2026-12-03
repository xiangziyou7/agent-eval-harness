"""Run from a source checkout with its package installed or PYTHONPATH=src."""

import sys

from agent_eval_harness.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["benchmark", *sys.argv[1:]]))
