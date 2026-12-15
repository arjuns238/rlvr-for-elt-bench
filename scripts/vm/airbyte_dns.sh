#!/usr/bin/env bash
# Runs ON the VM. Limits which outside names Airbyte's own programs can look up.
#
# Why: the rollout container's internet access is closed by rollout_guard.py,
# but a rollout also controls Airbyte, and Airbyte's connectors run in their own
# cluster with their own way out. Without a limit, a rollout could tell Airbyte
# to fetch a file from any address. Every name lookup inside the cluster goes
# through one resolver (CoreDNS), so the limit is put there: names on the list
# are looked up as before, and every other outside name fails to resolve.
#
#   airbyte_dns.sh restrict <file>   only the names in <file> (one per line) can be looked up;
#                                    a name also covers everything under it (a.example covers x.a.example)
#   airbyte_dns.sh open              put the original configuration back
#   airbyte_dns.sh show              print the configuration in use
#   airbyte_dns.sh check <name>...   try to look each name up from inside the cluster
#
# The list has to hold: the warehouse's addresses, the hosts of the tasks' flat
# files (and where those redirect to), and the names of the source containers.
# Names inside the cluster keep working; they are not on the list.
#
# What this does not stop: a connection to a bare IP address, which needs no lookup.
set -euo pipefail

KUBECTL=(sudo -n docker exec -i airbyte-abctl-control-plane kubectl --kubeconfig=/etc/kubernetes/admin.conf)
ORIGINAL="$HOME/elt-env/coredns_original.Corefile"

current() { "${KUBECTL[@]}" -n kube-system get configmap coredns -o jsonpath='{.data.Corefile}'; }

apply() {   # apply <file with a Corefile>: install it and restart the resolver so it takes effect now
  "${KUBECTL[@]}" -n kube-system create configmap coredns --from-file=Corefile=/dev/stdin \
      --dry-run=client -o yaml < "$1" | "${KUBECTL[@]}" apply -f - >/dev/null
  "${KUBECTL[@]}" -n kube-system rollout restart deployment coredns >/dev/null
  "${KUBECTL[@]}" -n kube-system rollout status deployment coredns --timeout=120s >/dev/null
}

case "${1:-show}" in
  restrict)
    LIST="${2:?file with allowed names}"
    mkdir -p "$(dirname "$ORIGINAL")"
    # Keep the original only once, so that `restrict` twice does not overwrite it with a restricted one.
    if [[ ! -f "$ORIGINAL" ]]; then current > "$ORIGINAL"; fi
    NEW="$(mktemp)"; trap 'rm -f "$NEW"' EXIT
    {
      # One block per allowed name: it and everything under it is passed on to the VM's resolver.
      grep -v -E '^\s*(#|$)' "$LIST" | sort -u | while read -r name; do
        printf '%s:53 {\n    errors\n    forward . /etc/resolv.conf\n    cache 30\n}\n' "$name"
      done
      # Everything else: names inside the cluster are answered, all other names are refused.
      cat <<'COREFILE'
.:53 {
    errors
    health {
       lameduck 5s
    }
    ready
    kubernetes cluster.local in-addr.arpa ip6.arpa {
       pods insecure
       fallthrough in-addr.arpa ip6.arpa
       ttl 30
    }
    prometheus :9153
    cache 30
    loop
    reload
    loadbalance
}
COREFILE
    } > "$NEW"
    apply "$NEW"
    echo "Airbyte's cluster can now look up only: $(grep -v -E '^\s*(#|$)' "$LIST" | sort -u | tr '\n' ' ')"
    echo "(for about half a minute a name looked up just before can still be answered; \`$0 check <name>\` shows the state)"
    ;;
  open)
    [[ -f "$ORIGINAL" ]] || { echo "no saved original configuration; nothing to restore" >&2; exit 1; }
    apply "$ORIGINAL"
    echo "original configuration restored"
    ;;
  show)
    current; echo
    ;;
  check)
    shift
    # Ask from one of Airbyte's own pods, the way a connector would.
    for name in "$@"; do
      if "${KUBECTL[@]}" -n airbyte-abctl exec deploy/airbyte-abctl-server -- \
           getent hosts "$name" >/dev/null 2>&1; then
        echo "resolves:        $name"
      else
        echo "does not resolve: $name"
      fi
    done
    ;;
  *)
    sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
