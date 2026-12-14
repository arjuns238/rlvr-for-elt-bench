#!/usr/bin/env bash
# Runs ON the VM. A rollout may read the full record of its own jobs, logs included
# (airbyte_gateway.py, INTERNAL_JOB_READS). This looks at what such a record holds that a
# rollout must not see: it fetches the record of each given job with Airbyte's admin login,
# the way the gateway does, and counts how often each of Airbyte's own secrets appears in it.
#
#   job_record_secrets.sh <job id> [<job id> ...]
#
# Only names, sizes and counts are printed, never a value. The secrets searched for are
# every value in Airbyte's Kubernetes secrets (its admin password, its signing keys, the
# passwords of its own database and storage). A count above 0 means the record must not be
# passed to a rollout unchanged.
set -euo pipefail

AIRBYTE_EMAIL="admin@example.com"
AIRBYTE_URL="http://localhost:8000"
kube() { sudo -n docker exec airbyte-abctl-control-plane kubectl --kubeconfig=/etc/kubernetes/admin.conf -n airbyte-abctl "$@"; }

tmp="$(mktemp -d)"; chmod 700 "$tmp"; trap 'rm -rf "$tmp"' EXIT

# Every value of every secret in Airbyte's namespace, one file per value, named after its place.
kube get secrets -o json | python3 -c '
import base64, json, os, sys
folder = sys.argv[1]
for secret in json.load(sys.stdin)["items"]:
    if secret.get("type", "").startswith("helm.sh/"):
        continue                                    # the chart itself, not a credential
    for key, value in (secret.get("data") or {}).items():
        text = base64.b64decode(value).decode("utf-8", "replace").strip()
        if len(text) >= 6:                          # shorter values (ports, "true") would match by chance
            name = secret["metadata"]["name"] + "." + key
            open(os.path.join(folder, name.replace("/", "_")), "w").write(text)
' "$tmp"
echo "secrets searched for: $(ls "$tmp" | wc -l) values from Airbyte's Kubernetes secrets"

password="$(cat "$tmp/airbyte-auth-secrets.instance-admin-password")"
for job in "$@"; do
  for address in jobs/get jobs/get_debug_info; do
    record="$tmp/record.json"
    code="$(printf 'user = "%s:%s"\n' "$AIRBYTE_EMAIL" "$password" \
      | curl -s -K - -o "$record" -w '%{http_code}' -H 'Content-Type: application/json' -X POST -d "{\"id\": $job}" "$AIRBYTE_URL/api/v1/$address")"
    echo "job $job, $address: http $code, $(wc -c < "$record") bytes"
    [[ "$code" == 200 ]] || continue
    python3 - "$tmp" "$record" <<'PY'
import os, sys
folder, record = sys.argv[1], open(sys.argv[2], encoding="utf-8", errors="replace").read()
hits = 0
for name in sorted(os.listdir(folder)):
    if name == "record.json":
        continue
    value = open(os.path.join(folder, name)).read()
    count = record.count(value)
    if count and value == "airbyte":
        # Airbyte's published default for its own database login is the word "airbyte",
        # which is in every class name of every log line. Not a leak; said here, not counted.
        print(f"    (the value of {name} is the default word 'airbyte', which the record holds {count} times as part of names)")
    elif count:
        hits += 1
        print(f"    FOUND {count} time(s): the value of {name}")
print(f"    {hits} of Airbyte's secrets appear in this record")
for word in ("password", "secret", "token", "Authorization", "Bearer ", "ELT_HARNESS", "private_key", "BEGIN "):
    print(f"    the word {word!r} appears {record.count(word)} time(s)")
PY
  done
done
