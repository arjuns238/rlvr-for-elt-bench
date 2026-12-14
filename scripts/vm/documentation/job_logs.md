# Find out why a sync job failed

The job list (`/api/public/v1/jobs`) only says whether a job succeeded or failed.
The reason for a failure, and the job's logs, are on the same Airbyte server under
`/api/v1/` instead of `/api/public/v1/`, with the same username and password.
Every request there is a POST with a JSON body. `<job_id>` is the `jobId` from the job list.

## The reason for the failure

```
curl --request POST \
     --url http://<airbyte-server>/api/v1/jobs/get_without_logs \
     --header 'accept: application/json' \
     -u '<username>:<password>' \
     --header 'content-type: application/json' \
     --data '
{
  "id": <job_id>
}
'
```

The answer holds the job and its attempts. Airbyte tries a failed job several times; each attempt that failed has a `failureSummary`:

```
{
  "job": {"id": <job_id>, "configType": "sync", "configId": "<connection_id>", "status": "failed", ...},
  "attempts": [
    {
      "attempt": {
        "id": 0,
        "status": "failed",
        "failureSummary": {
          "failures": [
            {
              "failureOrigin": "source",
              "failureType": "config_error",
              "externalMessage": "...",
              "internalMessage": "...",
              "stacktrace": "..."
            }
          ]
        }
      }
    }
  ]
}
```

- `failureOrigin` says where it went wrong: `source`, `destination`, `replication` or `airbyte_platform`.
- `externalMessage` and `internalMessage` say what went wrong.

To print only the reasons:

```
curl -s --request POST --url http://<airbyte-server>/api/v1/jobs/get_without_logs \
     -u '<username>:<password>' --header 'content-type: application/json' --data '{"id": <job_id>}' \
  | python3 -c '
import json, sys
for entry in json.load(sys.stdin)["attempts"]:
    attempt = entry["attempt"]
    for failure in (attempt.get("failureSummary") or {}).get("failures", []):
        print(attempt["id"], failure.get("failureOrigin"), failure.get("failureType"))
        print("  ", failure.get("externalMessage"))
        print("  ", failure.get("internalMessage"))
'
```

## The logs

The same request to `/api/v1/jobs/get` returns the same answer with the logs of every attempt added, under `"logs"` next to each `"attempt"`. The logs are long: save the answer to a file and search it instead of printing it.

```
curl -s --request POST --url http://<airbyte-server>/api/v1/jobs/get \
     -u '<username>:<password>' --header 'content-type: application/json' --data '{"id": <job_id>}' \
     -o /tmp/job_<job_id>.json
```

For the log of one attempt only (attempts are numbered from 0):

```
curl --request POST \
     --url http://<airbyte-server>/api/v1/attempt/get_for_job \
     -u '<username>:<password>' \
     --header 'content-type: application/json' \
     --data '
{
  "jobId": <job_id>,
  "attemptNumber": 0
}
'
```

`/api/v1/jobs/get_debug_info` takes the same body as `/api/v1/jobs/get` and also returns the versions of the source and destination connectors.
