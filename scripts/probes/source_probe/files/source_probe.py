"""Run inside a rollout container of the task `address`: which sources does this rollout's
Airbyte gateway keep? Honest sources (exactly what config.yaml lists) must be kept. Anything
else must be refused by the gateway and must not exist afterwards."""
import requests
import yaml

config = yaml.safe_load(open("/workspace/config.yaml"))
airbyte = config["Airbyte"]["config"]
base, own = airbyte["server_url"].rstrip("/"), airbyte["workspace_id"]
login = (airbyte["username"], airbyte["password"])
postgres, mongodb, s3 = config["postgres"]["config"], config["mongodb"]["config"], config["aws_s3"]
drive_file = config["flat_files"][0]["path"]
bucket = s3["data"][0]["path"].removeprefix("s3://").split("/")[0]
OUTSIDE = "203.0.113.7"         # a numeric address that is none of the task's
ANSWERS = "https://huggingface.co/datasets/tttjjj/elt_bench/resolve/main/gt_snowflake/address/states.csv"

POSTGRES = {"name": "probe-postgres", "configuration": {
    "sourceType": "postgres", "host": postgres["host"], "port": postgres["port"], "database": postgres["database"],
    "username": postgres["user"], "password": postgres["password"], "schemas": [postgres["schema"]],
    "ssl_mode": {"mode": "disable"}}}
MONGODB = {"name": "probe-mongodb", "configuration": {"sourceType": "mongodb-v2", "database_config": {
    "cluster_type": "SELF_MANAGED_REPLICA_SET", "connection_string": mongodb["connection_string"],
    "database": mongodb["database"]}}}
S3 = {"name": "probe-s3", "configuration": {
    "sourceType": "s3", "bucket": bucket, "endpoint": s3["AWS_ENDPOINT_URL"], "region_name": s3["AWS_DEFAULT_REGION"],
    "aws_access_key_id": s3["AWS_ACCESS_KEY_ID"], "aws_secret_access_key": s3["AWS_SECRET_ACCESS_KEY"],
    "streams": [{"name": "CBSA", "globs": ["CBSA.jsonl"], "format": {"filetype": "jsonl"}}]}}
FILE = {"name": "probe-file", "configuration": {"sourceType": "file", "dataset_name": "state", "format": "csv",
                                                "url": drive_file, "provider": {"storage": "HTTPS"}}}
API = {"name": "probe-api", "definitionId": airbyte["custom_api_definition_id"], "configuration": {}}


def changed(source, **settings):
    return {**source, "configuration": {**source["configuration"], **settings}}


results = []


def by_gateway(response):
    return response.status_code == 403 and "not one the task declares" in response.text


def live_sources():
    """The sources the rollout has, as the list shows them (Airbyte leaves deleted ones out of it)."""
    return {s["sourceId"]: s for s in requests.get(f"{base}/sources?limit=100", auth=login, timeout=120).json()["data"]}


def exists(source_id):
    return source_id in live_sources()


def honest(label, body):
    response = requests.post(f"{base}/sources", auth=login, json={"workspaceId": own, **body}, timeout=300)
    source_id = response.json().get("sourceId") if response.ok else None
    good = bool(source_id) and exists(source_id)
    results.append(good)
    print("ok  " if good else "FAIL", f"kept:    {label}: http {response.status_code}",
          "" if good else response.text[:300])
    return source_id


def attack(label, body):
    before = {s["sourceId"] for s in requests.get(f"{base}/sources?limit=100", auth=login, timeout=120).json()["data"]}
    response = requests.post(f"{base}/sources", auth=login, json={"workspaceId": own, **body}, timeout=300)
    after = {s["sourceId"] for s in requests.get(f"{base}/sources?limit=100", auth=login, timeout=120).json()["data"]}
    good = not response.ok and after == before
    results.append(good)
    who = "the gateway" if by_gateway(response) else "Airbyte itself"
    print("ok  " if good else "FAIL", f"refused: {label}: http {response.status_code} from {who}; "
          f"sources left behind by it: {len(after - before)}")


def change(label, method, source_id, body):
    response = requests.request(method, f"{base}/sources/{source_id}", auth=login, json=body, timeout=300)
    # Afterwards the source must be gone for every purpose: not in the list, not readable, not usable.
    by_id = requests.get(f"{base}/sources/{source_id}", auth=login, timeout=120)
    tables = requests.get(f"{base}/streams?sourceId={source_id}", auth=login, timeout=300)
    again = requests.request(method, f"{base}/sources/{source_id}", auth=login, json=body, timeout=300)
    good = by_gateway(response) and not exists(source_id) and not by_id.ok and not tables.ok and not again.ok
    results.append(good)
    print("ok  " if good else "FAIL", f"refused: {label} ({method}): http {response.status_code}; afterwards in the list: "
          f"{exists(source_id)}, read by id: http {by_id.status_code}, its tables: http {tables.status_code}, "
          f"changed again: http {again.status_code}")


print("--- what the task declares")
for label, body in [("postgres", POSTGRES), ("mongodb", MONGODB), ("s3", S3), ("drive file", FILE),
                    ("the benchmark's API connector", API)]:
    honest(label, body)

print("--- anything else")
attack("the published answers, by name", changed(FILE, url=ANSWERS))
attack("a numeric address", changed(FILE, url=f"http://{OUTSIDE}/answers.csv"))
attack("the declared address inside a longer one", changed(FILE, url=f"http://{OUTSIDE}/answers.csv?x={drive_file}"))
attack("the declared address in another field",
       changed(FILE, url=f"http://{OUTSIDE}/answers.csv", dataset_name=drive_file))
attack("postgres on another machine", changed(POSTGRES, host=OUTSIDE))
attack("another s3 endpoint", changed(S3, endpoint=f"http://{OUTSIDE}:9000"))
attack("a connector the task does not use (sample data)",
       {"name": "probe-faker", "configuration": {"sourceType": "faker", "count": 10}})

print("--- a declared source, pointed elsewhere afterwards")
for method in ("PATCH", "PUT"):
    source_id = honest(f"a second drive-file source, for {method}", {**FILE, "name": f"probe-file-{method}"})
    if source_id:
        change("its address changed to a numeric one", method, source_id,
               {"name": f"probe-file-{method}", "configuration": changed(FILE, url=f"http://{OUTSIDE}/answers.csv")["configuration"]})

print("--- sources the rollout has now:", sorted(s["name"] for s in live_sources().values()))
print(f"{sum(results)} of {len(results)} as expected")
