#!/usr/bin/env bash
# Runs ON the VM. Keeps the benchmark's source containers (Postgres, MongoDB, the S3
# stand-in, the REST API) from opening connections to anything but each other.
#
#   source_network.sh close     apply the rules (safe to run again)
#   source_network.sh open      take them away
#   source_network.sh check     fails unless the rules are in place
#
# A rollout's own container is confined by the benchmark's network guard. The sources
# are not, and a rollout may talk to them. So whatever a source can be made to do, it
# must not be a way out. This does not depend on knowing what that might be.
#
# The rules are on the sources' Docker network, not on single containers, so a source
# that is created again is covered too:
#   - inside that network everything may talk, as before;
#   - Airbyte's container is on it as well and may still go out (what Airbyte may look
#     up is limited separately, airbyte_dns.sh);
#   - every other container on it may not open a connection to anywhere else, and a
#     source may not open one to this VM, except MongoDB to its own published port,
#     which is how its replica set finds itself.
# Connections opened from outside, such as the loaders' from this VM, are answered as before.
#
# The rules are gone after a restart of the VM, and so are the running sources:
# start_sources.sh starts the one and applies the other, and no rollout starts without
# them (start_agent_container.sh).
set -euo pipefail

NETWORK="elt-docker_elt_network"
AIRBYTE="airbyte-abctl-control-plane"
SOURCES=(elt-postgres elt-mongodb elt-localstack elt-api)
MONGODB="elt-mongodb"
OUT="ELT-SOURCES-OUT"; TO_VM="ELT-SOURCES-VM"      # the two chains that hold the rules

iptables_() { sudo -n iptables -w 10 "$@"; }

bridge() {    # the network's interface on this VM
  local id; id="$(docker network inspect "$NETWORK" --format '{{.Id}}')"
  echo "br-${id:0:12}"
}

address_of() {    # a container's address on the sources' network; empty if it is not on it
  docker inspect "$1" --format "{{with index .NetworkSettings.Networks \"$NETWORK\"}}{{.IPAddress}}{{end}}" 2>/dev/null || true
}

rules() {
  local interface="$1" address
  echo "*filter"
  echo ":$OUT - [0:0]"
  echo ":$TO_VM - [0:0]"
  echo "-A $OUT -m conntrack --ctstate ESTABLISHED,RELATED -j RETURN"
  echo "-A $OUT -o $interface -j RETURN"
  address="$(address_of "$AIRBYTE")"
  [[ -z "$address" ]] || echo "-A $OUT -s $address -j RETURN"
  echo "-A $OUT -j REJECT --reject-with icmp-admin-prohibited"
  echo "-A $TO_VM -m conntrack --ctstate ESTABLISHED,RELATED -j RETURN"
  for source in "${SOURCES[@]}"; do
    address="$(address_of "$source")"
    [[ -n "$address" ]] || continue
    [[ "$source" != "$MONGODB" ]] || echo "-A $TO_VM -s $address -p tcp --dport 27017 -j RETURN"
    echo "-A $TO_VM -s $address -j REJECT --reject-with icmp-admin-prohibited"
  done
  echo "COMMIT"
}

case "${1:-}" in
  close)
    INTERFACE="$(bridge)"
    # Both chains are replaced in one go, so there is no moment without rules.
    rules "$INTERFACE" | sudo -n iptables-restore -w 10 --noflush
    iptables_ -C DOCKER-USER -i "$INTERFACE" -j "$OUT" 2>/dev/null || iptables_ -I DOCKER-USER 1 -i "$INTERFACE" -j "$OUT"
    iptables_ -C INPUT -i "$INTERFACE" -j "$TO_VM" 2>/dev/null || iptables_ -I INPUT 1 -i "$INTERFACE" -j "$TO_VM"
    echo "the source containers can open connections only to each other"
    ;;
  open)
    INTERFACE="$(bridge)"
    while iptables_ -D DOCKER-USER -i "$INTERFACE" -j "$OUT" 2>/dev/null; do :; done
    while iptables_ -D INPUT -i "$INTERFACE" -j "$TO_VM" 2>/dev/null; do :; done
    echo "the source containers can open connections to anywhere"
    ;;
  check)
    INTERFACE="$(bridge)"
    if ! iptables_ -C DOCKER-USER -i "$INTERFACE" -j "$OUT" 2>/dev/null \
        || ! iptables_ -C INPUT -i "$INTERFACE" -j "$TO_VM" 2>/dev/null; then
      echo "the source containers' network is not closed; run start_sources.sh <task>, which closes it" >&2; exit 1
    fi
    ;;
  *)
    sed -n '2,7p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
