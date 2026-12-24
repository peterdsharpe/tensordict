"""Writes the shell steps of the job test-subset to files, and its environment to GITHUB_ENV."""
import os
import pathlib

import yaml

text = pathlib.Path(".github/workflows/nightly_build.yml").read_text(encoding="utf-8")
job = yaml.safe_load(text)["jobs"]["test-subset"]
steps = [step for step in job["steps"] if "run" in step]
assert [step["name"] for step in steps] == [
    "Install PyTorch",
    "Install the wheel and the test dependencies",
    "Run the tests",
]
env = dict(job["env"])
for i, step in enumerate(steps):
    env.update(step.get("env", {}))
    pathlib.Path(os.environ["RUNNER_TEMP"], f"{i}.sh").write_text(step["run"], encoding="utf-8", newline="\n")
with open(os.environ["GITHUB_ENV"], "a") as f:
    f.writelines(f"{key}={value}\n" for key, value in env.items())
