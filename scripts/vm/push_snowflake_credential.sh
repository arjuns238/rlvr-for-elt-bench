#!/usr/bin/env bash
# Runs on the LAPTOP. Gives the VM the Snowflake login the agent uses.
#
# Reads snowflake_credential.json (git-ignored) and writes the agent's part of
# it on the VM in the shape the benchmark's own scripts expect:
#   ~/ELT-Bench/setup/destination/snowflake_credential.json
# The password travels through the SSH connection only. It is not printed and
# not written to any other local file. The harness key is NOT sent: only our
# own code needs it, and that runs on the laptop for now.
#
# Usage:
#   scripts/vm/push_snowflake_credential.sh azureuser@<vm ip>
set -euo pipefail

VM="${1:?usage: push_snowflake_credential.sh azureuser@<vm ip>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

python3 -I - "$REPO_ROOT/snowflake_credential.json" <<'EOF' \
  | ssh "$VM" 'f=~/ELT-Bench/setup/destination/snowflake_credential.json; cat > "$f"; chmod 600 "$f"'
import json, sys
ours = json.load(open(sys.argv[1]))
print(json.dumps({
    "account": ours["account"],
    "user": ours["agent"]["user"],
    "password": ours["agent"]["password"],
    "role": ours["agent"]["role"],
    "warehouse": ours["warehouse"],
}, indent=2))
EOF

ssh "$VM" 'ls -l ~/ELT-Bench/setup/destination/snowflake_credential.json | cut -d" " -f1,9;
           python3 -c "import json; d = json.load(open(\"$HOME/ELT-Bench/setup/destination/snowflake_credential.json\")); print(\"fields on the VM:\", sorted(d), \"| password length:\", len(d[\"password\"]))"'
