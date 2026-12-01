"""Turn a trained agent into a submission file and check it with the official validator.

  env/bin/python training/export.py spsa-004000
  env/bin/python training/export.py grad-0012 --out training/results/export/student_agent.py

It copies training/core_agent.py and replaces its MODEL block with the agent's weights, style and
pattern table and network (as base64 float16, the format the README recommends). It never overwrites
agents/student_agent.py: copy the result there yourself once you have checked it.
"""
import argparse
import base64
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import db
import gg
import league


def build(agent):
    """Return the text of student_agent.py for this agent."""
    core = gg.load_version(os.path.join(gg.ROOT, league.CORE))
    source = open(os.path.join(gg.ROOT, league.CORE), encoding="utf-8").read()
    start = source.index("# --- MODEL START")
    end = source.index("# --- MODEL END")
    model = agent["model"]
    weights = {**core.WEIGHTS, **model.get("weights", {})}
    style = {**core.STYLE, **{k: v for k, v in model.get("style", {}).items() if k == "contempt"}}
    patterns = ""
    if model.get("patterns"):
        table = np.load(os.path.join(db.RESULTS, model["patterns"])).astype(np.float16)
        patterns = base64.b64encode(table.tobytes()).decode("ascii")
    lines = ["# --- MODEL START (training/export.py replaces everything down to MODEL END)",
             f"# Trained agent {agent['id']} ({agent['method']}): {agent['note']}",
             "WEIGHTS = {"]
    lines += [f"    {name!r}: {float(value)!r}," for name, value in weights.items()]
    net = ""
    if model.get("net"):
        data = np.load(os.path.join(db.RESULTS, model["net"]))
        net = core.encode_net(data["W1"], data["b1"], data["w2"], float(data["b2"]))
    lines += ["}", f"STYLE = {style!r}", f"PATTERNS = {patterns!r}", f"NET = {net!r}", ""]
    return source[:start] + "\n".join(lines) + source[end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("agent", help="the agent id, as on the dashboard")
    parser.add_argument("--out", default=os.path.join(db.RESULTS, "export", "student_agent.py"))
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args()
    con = db.connect()
    agent = db.get_agent(con, args.agent)
    if agent is None or agent["path"] != league.CORE:
        sys.exit(f"{args.agent}: not a trained agent built on {league.CORE}")
    if agent["model"].get("style", {}).get("error_rate") or agent["model"].get("style", {}).get("max_depth"):
        sys.exit(f"{args.agent} is a deliberately weakened league agent; export a trained one")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    text = build(agent)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {args.out} ({len(text.encode()) / 1e6:.2f} MB; the limit is 5 MB)")
    if not args.no_validate:
        subprocess.run([os.path.join(gg.ROOT, "env", "bin", "python"), os.path.join(gg.ROOT, "validate_submission.py"),
                        args.out], cwd=gg.ROOT)
    print(f"To submit it: cp {args.out} agents/student_agent.py")


if __name__ == "__main__":
    main()
