#!/usr/bin/env bash
# Runs ON the VM. Shows what Airbyte itself has on record, read through its API
# with Airbyte's admin login. No secret is printed. Every subcommand only reads,
# except `cancel`, `create-workspace` and `delete-workspace`.
#
#   airbyte_jobs.sh jobs          one line per sync job: id, connection, status, duration, rows, bytes
#   airbyte_jobs.sh job <id>      the full record of one job, including per-table counts if Airbyte has them,
#                                 and for each attempt that failed, why
#   airbyte_jobs.sh connections   one line per connection: id, name, schedule, tables
#   airbyte_jobs.sh workspaces    the workspaces that exist
#   airbyte_jobs.sh cancel <id>   cancel one job
#   airbyte_jobs.sh create-workspace <name>    make a new, empty workspace (to test per-rollout isolation)
#   airbyte_jobs.sh delete-workspace <id>      remove a workspace
#   airbyte_jobs.sh evidence <workspace id>    everything on record for one workspace, as one JSON
#                                              document: connections, sources, destinations, and
#                                              every job with its per-table row counts and, for
#                                              each attempt that failed, why it failed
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

# For jq: why one attempt failed, as Airbyte recorded it, without the stack trace.
# (A rollout reads the same from Airbyte itself, through its gateway: documentation/job_logs.md.)
WHY_FAILED='def why_failed: [.failureSummary.failures[]?
  | {failureOrigin, failureType, externalMessage: (.externalMessage // "" | .[0:2000]), internalMessage: (.internalMessage // "" | .[0:2000])}];'

api() {
  # api <path under the server root> [extra curl arguments]
  local path="$1"; shift
  printf 'user = "%s:%s"\n' "$AIRBYTE_EMAIL" "${PASSWORD:-$(airbyte_password)}" \
    | curl -s -K - -H 'Content-Type: application/json' -H 'accept: application/json' "$@" "$AIRBYTE_URL/$path"
}

every() {
  # every <list and its query>: all entries of one of the public API's lists, one per line. A list comes
  # 100 at a time, oldest first, so reading one page would leave out the newest.
  local offset=0 page
  while :; do
    page="$(api "api/public/v1/$1&limit=100&offset=$offset" --fail --show-error)"
    jq -c '.data[]?' <<<"$page"
    (( $(jq '.data | length' <<<"$page") == 100 )) || break
    offset=$((offset + 100))
  done
}

case "${1:-jobs}" in
  jobs)
    api "api/public/v1/jobs?limit=100" \
      | jq -r '.data[] | [.jobId, .connectionId, .status, .jobType, .startTime, (.duration // ""), (.rowsSynced // ""), (.bytesSynced // "")] | @tsv'
    ;;
  job)
    # The internal API keeps more detail than the public one: attempts and per-stream statistics.
    api "api/v1/jobs/get" -X POST -d "{\"id\": ${2:?job id}}" \
      | jq "$WHY_FAILED"'
            {job: .job | {id, configType, status, createdAt, updatedAt, aggregatedStats, streamAggregatedStats},
             attempts: [.attempts[] | .attempt | {id, status, createdAt, endedAt, recordsSynced, bytesSynced, totalStats, streamStats,
                                                  failures: why_failed}]}'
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
  evidence)
    # This is what the environment reads to decide whether Airbyte loaded each table.
    # Answers go through files, because a job's full record is too long for a command line.
    # --fail: an error from Airbyte has to stop this script. Read as an answer it would look like
    # a workspace in which nothing was loaded, and a correct rollout would be paid 0.
    workspace="${2:?workspace id}"
    tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
    PASSWORD="$(airbyte_password)"      # looked up once, not for every request
    for kind in connections sources destinations; do
      every "$kind?workspaceIds=$workspace&includeDeleted=true" > "$tmp/$kind.jsonl"
    done
    every "jobs?workspaceIds=$workspace" > "$tmp/jobs.jsonl"
    : > "$tmp/details.jsonl"
    for id in $(jq -r '.jobId' "$tmp/jobs.jsonl"); do
      # The internal API keeps per-table statistics that the public one leaves out. This address also
      # gives Airbyte's own total per table over all attempts of the job (streamAggregatedStats).
      # Only the fields that are used are kept.
      api "api/v1/jobs/get_without_logs" -X POST -d "{\"id\": $id}" --fail --show-error \
        | jq -c "$WHY_FAILED"'
                 {job: (.job | {id, configType, configId, status, streamAggregatedStats}),
                  attempts: [.attempts[] | {attempt: (.attempt | {id, status, totalStats, streamStats, failures: why_failed})}]}' \
        >> "$tmp/details.jsonl"
    done
    jq -n --slurpfile c "$tmp/connections.jsonl" --slurpfile s "$tmp/sources.jsonl" \
          --slurpfile d "$tmp/destinations.jsonl" --slurpfile j "$tmp/jobs.jsonl" --slurpfile jd "$tmp/details.jsonl" \
      '{connections: $c, sources: $s, destinations: $d, jobs: $j, job_details: $jd}'
    ;;
  cancel)
    api "api/public/v1/jobs/${2:?job id}" -X DELETE | jq -c '{jobId, status}'
    ;;
  *)
    sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
