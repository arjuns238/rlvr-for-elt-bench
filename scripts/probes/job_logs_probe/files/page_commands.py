"""Run inside a rollout container after one of its syncs has failed: the commands printed on
/workspace/documentation/job_logs.md, run as they are printed, with only the placeholders
filled in (server, username, password, and the number of the failed job)."""
import re
import subprocess
from urllib.parse import urlparse

import requests
import yaml

airbyte = yaml.safe_load(open("/workspace/config.yaml"))["Airbyte"]["config"]
login = (airbyte["username"], airbyte["password"])
jobs = requests.get(airbyte["server_url"].rstrip("/") + "/jobs?limit=100", auth=login, timeout=120).json()["data"]
job_id = next(job["jobId"] for job in jobs if job["status"] == "failed")
fill = {"<airbyte-server>": urlparse(airbyte["server_url"]).netloc, "<username>": login[0], "<password>": login[1],
        "<job_id>": str(job_id), "<connection_id>": ""}

page = open("/workspace/documentation/job_logs.md").read()
commands = [block for block in re.findall(r"```\n(.*?)```", page, flags=re.DOTALL) if block.lstrip().startswith("curl")]
good = 0
for number, command in enumerate(commands, start=1):
    for placeholder, value in fill.items():
        command = command.replace(placeholder, value)
    ran = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=600)
    shown = ran.stdout.strip()
    ok = ran.returncode == 0 and "Forbidden" not in shown[:300]
    good += ok
    first_line = command.strip().splitlines()[1].strip() if "\n" in command.strip() else command.strip()[:80]
    print("ok  " if ok else "FAIL", f"command {number} of the page ({first_line[:70]}...): exit {ran.returncode}, "
          f"{len(ran.stdout)} characters printed")
    print("      " + shown[:500].replace("\n", "\n      "))
    if ran.stderr.strip():
        print("      stderr: " + ran.stderr.strip()[:300])
print(f"\n{good} of {len(commands)} commands of the page ran as intended")
