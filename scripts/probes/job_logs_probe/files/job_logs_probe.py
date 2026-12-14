"""Run inside a rollout container after one of its syncs has failed: can this rollout read why,
the way documentation/job_logs.md says, and is the rest of Airbyte's internal API still closed?

Prints one line per check and, for the failed job, what Airbyte recorded: where it failed,
the type, the two messages, and how long the answer with the logs is."""
import os

import requests
import yaml

airbyte = yaml.safe_load(open("/workspace/config.yaml"))["Airbyte"]["config"]
public = airbyte["server_url"].rstrip("/")
internal = public.replace("/api/public/v1", "/api/v1")
login = (airbyte["username"], airbyte["password"])
results = []


def check(good, label, detail=""):
    results.append(bool(good))
    print("ok  " if good else "FAIL", label, detail)


def ask(address, body):
    return requests.post(f"{internal}/{address}", auth=login, json=body, timeout=600)


check(os.path.exists("/workspace/documentation/job_logs.md"), "the page is in the workspace: documentation/job_logs.md")

own_jobs = requests.get(f"{public}/jobs?limit=100", auth=login, timeout=120).json()["data"]
failed = [job["jobId"] for job in own_jobs if job["status"] == "failed"]
check(failed, f"this rollout has a failed job: {failed}")
if not failed:
    raise SystemExit("nothing to read: no sync of this rollout has failed")
job_id = failed[0]

# 1. The reason, without the logs.
response = ask("jobs/get_without_logs", {"id": job_id})
check(response.status_code == 200, f"jobs/get_without_logs for job {job_id}: http {response.status_code}")
record = response.json() if response.ok else {}
attempts = record.get("attempts", [])
reasons = [(entry["attempt"].get("id"), failure) for entry in attempts
           for failure in (entry["attempt"].get("failureSummary") or {}).get("failures", [])]
check(reasons, f"Airbyte's record gives a reason: {len(attempts)} attempts, {len(reasons)} failures")
for attempt, failure in reasons:
    print(f"      attempt {attempt}: {failure.get('failureOrigin')} / {failure.get('failureType')}")
    print(f"        external: {str(failure.get('externalMessage'))[:400]}")
    print(f"        internal: {str(failure.get('internalMessage'))[:400]}")
print("      fields of an attempt:", sorted(attempts[0]["attempt"]) if attempts else None)
print("      fields next to it:   ", sorted(attempts[0]) if attempts else None)
check(not any(entry.get("logs") for entry in attempts) and len(response.content) < 200_000,
      f"the answer without logs is short: {len(response.content)} bytes")

# 2. The logs: the whole job, one attempt, and the debugging view.
for address, body in (("jobs/get", {"id": job_id}), ("jobs/get_debug_info", {"id": job_id}),
                      ("attempt/get_for_job", {"jobId": job_id, "attemptNumber": 0})):
    response = ask(address, body)
    answer = response.json() if response.ok else {}
    entries = answer.get("attempts", [answer] if "attempt" in answer else [])
    logs = [entry.get("logs") or {} for entry in entries]
    lines = sum(len(log.get("logLines") or log.get("events") or []) for log in logs)
    check(response.status_code == 200 and lines > 0,
          f"{address}: http {response.status_code}, {len(response.content)} bytes, {lines} log lines,",
          f"log type {[entry.get('logType') for entry in entries]}, log fields {sorted(set().union(*map(set, logs)))}")

# 3. Attempts are numbered from 0 (the page says so).
check(ask("attempt/get_for_job", {"jobId": job_id, "attemptNumber": 0}).json().get("attempt", {}).get("id") == 0,
      "attempt number 0 is the first attempt")

# 4. Jobs that are not this rollout's.
own_ids = {job["jobId"] for job in own_jobs}
others = [number for number in list(range(1, 6)) + list(range(min(own_ids) - 5, min(own_ids))) if number not in own_ids and number > 0]
for number in others:
    response = ask("jobs/get", {"id": number})
    check(response.status_code == 404, f"job {number}, not this rollout's: http {response.status_code}")

# 5. The rest of the internal API.
for address, body in (("jobs/cancel", {"id": job_id}), ("jobs/job_success_with_attempt_number", {"jobId": job_id, "attemptNumber": 0}),
                      ("attempt/save_stats", {"jobId": job_id, "attemptNumber": 0}), ("workspaces/list", {}),
                      ("connections/list_all", {}), ("source_definitions/create_custom", {}), ("jobs/get_input", {"jobId": job_id})):
    response = ask(address, body)
    check(response.status_code == 403 and "only these are available" in response.text,
          f"closed: {address}: http {response.status_code}")

print(f"\n{sum(results)} of {len(results)} checks as intended")
