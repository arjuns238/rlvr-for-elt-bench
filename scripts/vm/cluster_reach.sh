#!/usr/bin/env bash
# Runs ON the VM, once, by hand. Answers: with only the name limit in place, can a program
# inside Airbyte's cluster open a connection to a numeric address? And would the published
# answer file be served to someone who asks for it by number instead of by name?
set -uo pipefail
KUBECTL=(docker exec airbyte-abctl-control-plane kubectl --kubeconfig=/etc/kubernetes/admin.conf -n airbyte-abctl)
try() {   # try <address> <port>: open a TCP connection from one of Airbyte's own pods
  if "${KUBECTL[@]}" exec deploy/airbyte-abctl-server -- timeout 8 bash -c "exec 3<>/dev/tcp/$1/$2" 2>/dev/null; then
    echo "from Airbyte's cluster: $1 port $2 can be reached"
  else
    echo "from Airbyte's cluster: $1 port $2 can NOT be reached"
  fi
}
echo "--- a name outside the list"
"${KUBECTL[@]}" exec deploy/airbyte-abctl-server -- getent hosts huggingface.co >/dev/null 2>&1 \
  && echo "huggingface.co resolves inside the cluster" || echo "huggingface.co does not resolve inside the cluster"
echo "--- numeric addresses"
try 1.1.1.1 80
ANSWERS_ADDRESS="$(getent ahostsv4 huggingface.co | awk '{print $1; exit}')"    # looked up on the VM itself, not in the cluster
echo "huggingface.co is at $ANSWERS_ADDRESS (looked up on the VM)"
try "$ANSWERS_ADDRESS" 443
echo "--- asking that address for the answer file, from the VM"
FILE_PATH="/datasets/tttjjj/elt_bench/resolve/main/gt_snowflake/human_resources/locations.csv"
curl -sS -m 20 -o /dev/null -w "by number, checking the certificate:      http %{http_code}\n" "https://$ANSWERS_ADDRESS$FILE_PATH" 2>&1 | tail -1
curl -sSk -m 20 -o /dev/null -w "by number, not checking the certificate:  http %{http_code}\n" "https://$ANSWERS_ADDRESS$FILE_PATH" 2>&1 | tail -1
curl -sSL -m 20 -o /dev/null -w "by name (for comparison):                 http %{http_code}\n" "https://huggingface.co$FILE_PATH" 2>&1 | tail -1
