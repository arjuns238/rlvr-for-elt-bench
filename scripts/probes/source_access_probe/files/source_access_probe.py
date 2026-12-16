"""Runs inside a rollout's container. What can this rollout do with the sources it was given?

Uses only what every rollout has: its own config.yaml and the programs in its container.
Prints one line per check, and at the end how many were as intended and which were
not (scripts/scripted_rollout.py shows the last 300 characters of a command's output).
"""
import sys
import urllib.error
import urllib.request

import psycopg2
import yaml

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
