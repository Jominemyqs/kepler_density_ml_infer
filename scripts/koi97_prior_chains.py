"""Run independent exact-R1 reference chains only where no matching archive exists."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from koi97_prior_audit import OUT, case_names


def one(job):
    key, name = job
    dest = OUT / key
    if key in ("P0", "P1") and name == "real":
        return
    for steps in (1600, 3600, 8000):
        file = dest / f"{name}_delayed{steps}.json"
        if not file.exists():
            with file.with_suffix(".log").open("w") as stream:
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(Path(__file__).with_name("koi97_prior_audit.py")),
                        key,
                        "chain",
                        "--case",
                        name,
                        "--steps",
                        str(steps),
                    ],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        result = json.loads(file.read_text())
        print(key, name, steps, result["passed"], flush=True)
        if result["passed"]:
            return
    print(
        f"Direct reference unresolved: {key} {name}; see alternative reference runs.",
        flush=True,
    )


if __name__ == "__main__":
    jobs = [
        (k, n) for k in ("P2", "P3tight", "P3weak", "P1", "P0") for n in case_names(k)
    ]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, jobs))
