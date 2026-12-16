"""Runs inside a rollout's container. Can Airbyte read every source this task declares?

Makes one Airbyte source per kind in config.yaml, with the logins given there, and asks
Airbyte for the tables it offers. Airbyte connects to the source to answer that. Run it
after changing how the source containers are closed off: they have to stay readable.
The sources go with the rollout's Airbyte workspace when the rollout is removed.
"""
import sys

import requests
import yaml

config = yaml.safe_load(open("/workspace/config.yaml"))
airbyte = config["Airbyte"]["config"]
base, workspace = airbyte["server_url"].rstrip("/"), airbyte["workspace_id"]
login = (airbyte["username"], airbyte["password"])

wanted = {}         # label -> (the source, the tables it has to offer)
if "postgres" in config:
    p = config["postgres"]["config"]
    wanted["postgres"] = ({"configuration": {
        "sourceType": "postgres", "host": p["host"], "port": p["port"], "database": p["database"], "username": p["user"],
        "password": p["password"], "schemas": [p["schema"]], "ssl_mode": {"mode": "disable"}}}, set(p["tables"]))
if "mongodb" in config:
    m = config["mongodb"]["config"]
    wanted["mongodb"] = ({"configuration": {"sourceType": "mongodb-v2", "database_config": {
        "cluster_type": "SELF_MANAGED_REPLICA_SET", "connection_string": m["connection_string"], "database": m["database"]}}},
        set(m["tables"]))
if "aws_s3" in config:
    s3 = config["aws_s3"]
    files = {item["table"]: item["path"].removeprefix("s3://").split("/", 1) for item in s3["data"]}
    wanted["s3"] = ({"configuration": {
        "sourceType": "s3", "bucket": next(iter(files.values()))[0], "endpoint": s3["AWS_ENDPOINT_URL"],
        "region_name": s3["AWS_DEFAULT_REGION"], "aws_access_key_id": s3["AWS_ACCESS_KEY_ID"],
        "aws_secret_access_key": s3["AWS_SECRET_ACCESS_KEY"],
        "streams": [{"name": table, "globs": [key], "format": {"filetype": key.rsplit(".", 1)[1]}} for table, (_, key) in files.items()]}},
        set(files))
for item in config.get("flat_files", []):
    wanted[f"flat file {item['table']}"] = ({"configuration": {
        "sourceType": "file", "dataset_name": item["table"], "format": item["format"], "url": item["path"],
        "provider": {"storage": "HTTPS"}}}, {item["table"]})
if "custom_api" in config:
    wanted["rest api"] = ({"definitionId": airbyte["custom_api_definition_id"], "configuration": {}},
                          set(config["custom_api"]["config"]["tables"]))

wrong = []
for label, (source, tables) in wanted.items():
    made = requests.post(f"{base}/sources", auth=login, json={"workspaceId": workspace, "name": f"reads {label}", **source}, timeout=300)
    offered, said = set(), made.text[:120]
    if made.ok:
        answer = requests.get(f"{base}/streams", auth=login, params={"sourceId": made.json()["sourceId"]}, timeout=300)
        said = answer.text[:120]
        if answer.ok:
            offered = {stream["streamName"].lower() for stream in answer.json()}
    missing = {table for table in tables if table.lower() not in offered}
    print(("WRONG " if missing else "ok    ") + f"Airbyte reads {label}: {len(tables) - len(missing)} of {len(tables)} tables"
          + (f"  ({said})" if missing else ""))
    if missing:
        wrong.append(label)
print(f"{len(wanted) - len(wrong)} of {len(wanted)} sources readable ({', '.join(wanted)}); not readable: {', '.join(wrong) or 'none'}")
sys.exit(1 if wrong else 0)
