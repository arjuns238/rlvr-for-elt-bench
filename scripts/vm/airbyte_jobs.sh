#!/usr/bin/env bash
# Runs ON the VM. Shows what Airbyte itself has on record, read through its API
# with Airbyte's admin login. No secret is printed. Every subcommand only reads,
# except `cancel`, `create-workspace` and `delete-workspace`.
#
#   airbyte_jobs.sh jobs          one line per sync job: id, connection, status, duration, rows, bytes
#   airbyte_jobs.sh job <id>      the full record of one job, including per-table counts if Airbyte has them
#   airbyte_jobs.sh connections   one line per connection: id, name, schedule, tables
#   airbyte_jobs.sh workspaces    the workspaces that exist
#   airbyte_jobs.sh cancel <id>   cancel one job
#   airbyte_jobs.sh create-workspace <name>    make a new, empty workspace (to test per-rollout isolation)
#   airbyte_jobs.sh delete-workspace <id>      remove a workspace
#
# This is what the environment would read to check that Airbyte did the loading.
set -euo pipefail

AIRBYTE_EMAIL="admin@example.com"
AIRBYTE_URL="http://localhost:8000"

airbyte_password() {
  sudo -n docker exec airbyte-abctl-control-plane \
    kubectl --kubeconfig=/etc/kubernetes/admin.conf -n airbyte-abctl \
    get secret airbyte-auth-secrets -o jsonpath='{.data.instance-admin-password}' | base64 -d
}

api() {
  # api <path under the server root> [extra curl arguments]
  local path="$1"; shift
  printf 'user = "%s:%s"\n' "$AIRBYTE_EMAIL" "$(airbyte_password)" \
    | curl -s -K - -H 'Content-Type: application/json' -H 'accept: application/json' "$@" "$AIRBYTE_URL/$path"
}

case "${1:-jobs}" in
  jobs)
    api "api/public/v1/jobs?limit=100" \
      | jq -r '.data[] | [.jobId, .connectionId, .status, .jobType, .startTime, (.duration // ""), (.rowsSynced // ""), (.bytesSynced // "")] | @tsv'
    ;;
  job)
    # The internal API keeps more detail than the public one: attempts and per-stream statistics.
    api "api/v1/jobs/get" -X POST -d "{\"id\": ${2:?job id}}" \
      | jq '{job: .job | {id, configType, status, createdAt, updatedAt, aggregatedStats, streamAggregatedStats},
             attempts: [.attempts[] | .attempt | {id, status, createdAt, endedAt, recordsSynced, bytesSynced, totalStats, streamStats}]}'
    ;;
  connections)
    api "api/public/v1/connections?limit=100" \
      | jq -r '.data[] | [.connectionId, .name, .status, (.schedule.scheduleType // ""), ([.configurations.streams[]?.name] | join(","))] | @tsv'
    ;;
  workspaces)
    api "api/public/v1/workspaces" | jq -r '.data[] | [.workspaceId, .name] | @tsv'
    ;;
  create-workspace)
    api "api/public/v1/workspaces" -X POST -d "{\"name\": \"${2:?workspace name}\"}" | jq -c '{workspaceId, name, message, detail}'
    ;;
  delete-workspace)
    api "api/public/v1/workspaces/${2:?workspace id}" -X DELETE -w 'HTTP %{http_code}\n'
    ;;
  cancel)
    api "api/public/v1/jobs/${2:?job id}" -X DELETE | jq -c '{jobId, status}'
    ;;
  *)
    sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
