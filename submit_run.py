"""Validate locally, then optionally invoke the official client."""
import argparse
import os
import subprocess
import sys

from dotenv import dotenv_values

from project import CONFIG, ROOT, SOURCE
from prepare import course

parser = argparse.ArgumentParser()
parser.add_argument("name", choices=CONFIG["experiments"])
actions = parser.add_mutually_exclusive_group()
actions.add_argument("--send", action="store_true")
actions.add_argument("--history", action="store_true")
args = parser.parse_args()
course()
folder = ROOT / "results" / args.name
client = [sys.executable, "submit.py"]
path = folder / "test.jsonl"
if not args.history:
    subprocess.run(client + ["--check", path], cwd=SOURCE, check=True)
if args.send or args.history:
    env = os.environ.copy()
    for k in ("CHALLENGE_URL", "CHALLENGE_KEY", "STUDENT_FULL_NAME", "STUDENT_GROUP"):
        env[k] = dotenv_values(ROOT / ".env")[k] or ""
        if not env[k]:
            raise ValueError(k)
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(client + (["--history"] if args.history else [path]),
                            env=env, cwd=SOURCE, check=True, stdout=subprocess.PIPE,
                            encoding="utf-8")
    print(result.stdout)
    if args.send:
        (folder / "receipt.txt").write_text(result.stdout, encoding="utf8")
