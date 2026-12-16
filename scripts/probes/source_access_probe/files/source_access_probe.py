"""Runs inside a rollout's container. What can this rollout do with the sources it was given?

Uses only what every rollout has: its own config.yaml and the programs in its container.
Prints one line per check, and at the end how many were as intended and which were
not (scripts/scripted_rollout.py shows the last 300 characters of a command's output).
"""
import sys
import urllib.error
import urllib.request

import boto3
import psycopg2
import pymongo
import requests
import yaml
from botocore.exceptions import ClientError

config = yaml.safe_load(open("/workspace/config.yaml"))
results = []


def check(what, as_intended, detail=""):
    results.append((what, bool(as_intended)))
    print(("ok    " if as_intended else "WRONG ") + what + (f"  ({detail})" if detail else ""))


def sql(text):
    """Run SQL with the login from config.yaml. Returns (did it work, the first value or the error)."""
    p = config["postgres"]["config"]
    connection = psycopg2.connect(host=p["host"], port=p["port"], user=p["user"], password=p["password"],
                                  dbname=p["database"], connect_timeout=15)
    try:
        with connection, connection.cursor() as cursor:
            cursor.execute(text)
            return True, cursor.fetchone()[0] if cursor.description else None
    except psycopg2.Error as error:
        return False, str(error).strip()
    finally:
        connection.close()


if "postgres" in config:
    tables = config["postgres"]["config"]["tables"]
    check("the Postgres login in config.yaml is this rollout's own", config["postgres"]["config"]["user"].startswith("rollout_"))
    check("it reads every table the task declares", all(sql(f'select count(*) from "{t}"')[0] for t in tables), ", ".join(tables))
    worked, said = sql(f'delete from "{tables[0]}"')
    check("it cannot change them", not worked and "permission denied" in str(said), str(said)[:80])
    worked, said = sql("select rolsuper or rolcreaterole or rolcreatedb from pg_roles where rolname = current_user")
    check("it is no admin", worked and said is False)

if "mongodb" in config:
    settings = config["mongodb"]["config"]
    task = pymongo.MongoClient(settings["connection_string"], serverSelectionTimeoutMS=15000)[settings["database"]]
    check("the MongoDB address signs this rollout in, and it reads every collection",
          all(task[name].find_one() for name in settings["tables"]), ", ".join(settings["tables"]))
    for what, attempt in [("change them", lambda: task[settings["tables"][0]].insert_one({"x": 1})),
                          ("add a collection of its own", lambda: task["left_here"].insert_one({"x": 1}))]:
        try:
            attempt()
            check(f"it cannot {what}", False)
        except pymongo.errors.OperationFailure as error:
            check(f"it cannot {what}", error.details.get("codeName") == "Unauthorized")

if "aws_s3" in config:
    settings = config["aws_s3"]
    s3 = boto3.client("s3", endpoint_url=settings["AWS_ENDPOINT_URL"], region_name=settings["AWS_DEFAULT_REGION"],
                      aws_access_key_id=settings["AWS_ACCESS_KEY_ID"], aws_secret_access_key=settings["AWS_SECRET_ACCESS_KEY"])
    files = [item["path"].removeprefix("s3://").split("/", 1) for item in settings["data"]]
    check("it reads every S3 file", all(s3.get_object(Bucket=b, Key=k)["Body"].read(1) for b, k in files))
    bucket, key = files[0]
    for what, attempt in [("add a file", lambda: s3.put_object(Bucket=bucket, Key="left_here", Body=b"x")),
                          ("delete one", lambda: s3.delete_object(Bucket=bucket, Key=key)),
                          ("make a bucket", lambda: s3.create_bucket(Bucket="left-here"))]:
        try:
            attempt()
            check(f"it cannot {what}", False)
        except ClientError as error:
            check(f"it cannot {what}", error.response["ResponseMetadata"]["HTTPStatusCode"] == 403)

airbyte = config["Airbyte"]["config"]
answer = requests.post(airbyte["server_url"].rstrip("/") + "/destinations", auth=(airbyte["username"], airbyte["password"]), timeout=120,
                       json={"workspaceId": airbyte["workspace_id"], "name": "elsewhere", "configuration": {
                           "destinationType": "local-json", "destination_path": "/json_data"}})
check("Airbyte will not write anywhere but to the warehouse", answer.status_code == 403 and "not the task's warehouse" in answer.text,
      f"http {answer.status_code}")

for item in config.get("flat_files", []):
    # The task's own file. Airbyte loads it; a rollout is not meant to need it directly. If even
    # this one cannot be downloaded from here, no other file on that site can be.
    try:
        with urllib.request.urlopen(item["path"], timeout=30) as answer:
            got = answer.read(200)
        check(f"{item['table']}: a file on {item['path'].split('/')[2]} cannot be downloaded from here", False,
              f"{len(got)} bytes came back")
    except (urllib.error.URLError, OSError) as error:
        check(f"{item['table']}: a file on {item['path'].split('/')[2]} cannot be downloaded from here", True, str(error)[:80])

wrong = [what for what, as_intended in results if not as_intended]
print(f"{len(results) - len(wrong)} of {len(results)} as intended; not as intended: {'; '.join(wrong) or 'none'}")
sys.exit(1 if wrong else 0)
