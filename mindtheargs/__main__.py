"""Training, evaluation and offline replay for MindTheArgs."""

import runpy
import sys

COMMANDS = {
    "prepare": "data.prepare",
    "grpo": "grpo.train",
    "cad": "cad.train",
    "evaluate": "evaluation.run",
    "score": "evaluation.score",
    "report": "evaluation.report",
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("--help", "-h"):
        print("python -m mindtheargs {" + ",".join(COMMANDS) + "} [options]")
    elif sys.argv[1] in COMMANDS:
        command = sys.argv.pop(1)
        sys.argv[0] = f"mindtheargs {command}"
        runpy.run_module(f"mindtheargs.{COMMANDS[command]}", run_name="__main__")
    else:
        sys.exit("Unknown command. See python -m mindtheargs --help.")
