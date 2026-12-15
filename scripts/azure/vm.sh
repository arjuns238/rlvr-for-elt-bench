#!/usr/bin/env bash
# One Linux VM on Azure for running the ELT-Bench stack by hand
# (Airbyte plus the benchmark's source containers need more memory than the laptop has).
#
# Usage:
#   scripts/azure/vm.sh create     create the resource group, the VM and its network pieces (starts billing)
#   scripts/azure/vm.sh stop       deallocate the VM                          (stops compute billing)
#   scripts/azure/vm.sh start      start it again
#   scripts/azure/vm.sh resize <size>   change the VM's size while it is stopped, e.g. Standard_D16s_v4
#                                       (the disk and everything on it stay as they are)
#   scripts/azure/vm.sh auto-shutdown <HHMM>   move the daily deallocation to this UTC time, e.g. 1230
#                                       (for a run that would cross the usual one; put it back afterwards)
#   scripts/azure/vm.sh allow-ssh  re-point the SSH rule at this machine's current public IP
#   scripts/azure/vm.sh ssh        open a shell on the VM
#   scripts/azure/vm.sh status     show power state and public IP
#   scripts/azure/vm.sh delete     delete the whole resource group: the VM, its disk and its network pieces
#
# AZ_RG and VM_NAME in the environment pick another resource group and VM (see the settings below).
#
# Cost (Azure public price list, westus3, checked 2026-12-12):
#   Standard_D4s_v4 (4 vCPU, 16 GB)  $0.192 per hour while running
#   128 GB standard SSD disk         $9.60 per month for as long as it exists, running or not
#
# Every `az` call names the subscription explicitly, so nothing here depends on
# or changes the CLI's default subscription.
set -euo pipefail

# ---- settings ---------------------------------------------------------------
# The subscription to bill is kept out of this file, because the repository is public.
# It is read from AZ_SUBSCRIPTION in the environment, or from the git-ignored file .env at
# the top of the repository (one line: AZ_SUBSCRIPTION=<subscription id>). There is no
# fallback to the CLI's default subscription: if it is not set, nothing runs.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z "${AZ_SUBSCRIPTION:-}" && -f "$REPO_ROOT/.env" ]]; then
  AZ_SUBSCRIPTION="$(sed -n 's/^AZ_SUBSCRIPTION=//p' "$REPO_ROOT/.env" | tail -1)"
fi
: "${AZ_SUBSCRIPTION:?set AZ_SUBSCRIPTION, or put AZ_SUBSCRIPTION=<subscription id> in $REPO_ROOT/.env}"
AZ_LOCATION="westus3"
# The resource group and the VM's name can be set from the environment, for a second VM next to
# the first:  AZ_RG=elt-bench-2 VM_NAME=elt-bench-2-vm scripts/azure/vm.sh create
# Give each VM a group of its own: `delete` removes the whole group.
AZ_RG="${AZ_RG:-elt-bench}"      # resource group used only by this project; `create` makes it, `delete` removes it
VM_NAME="${VM_NAME:-elt-bench-vm}"
VM_SIZE="Standard_D4s_v4"        # D4s_v5 is "NotAvailableForSubscription" in westus3; this size is allowed
VM_IMAGE="Ubuntu2204"
VM_DISK_GB=128
VM_USER="azureuser"
SSH_PUBLIC_KEY="$HOME/.ssh/id_ed25519.pub"
AUTO_SHUTDOWN_UTC="0800"         # daily deallocation at 08:00 UTC, so a forgotten VM stops billing compute

NSG_NAME="$VM_NAME-nsg"
IP_NAME="$VM_NAME-ip"
VNET_NAME="$VM_NAME-vnet"
# -----------------------------------------------------------------------------

az_() { command az "$@" --subscription "$AZ_SUBSCRIPTION"; }

my_public_ip() {
  # Asks a public service what address this machine appears as. Sends nothing else.
  local ip
  ip="$(curl -s --max-time 15 https://api.ipify.org)"
  [[ "$ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "could not determine this machine's public IP" >&2; exit 1; }
  echo "$ip"
}

vm_public_ip() {
  az_ network public-ip show -g "$AZ_RG" -n "$IP_NAME" --query ipAddress -o tsv
}

allow_ssh() {
  # SSH is open to this machine's address only, never to the whole internet.
  local ip; ip="$(my_public_ip)"
  az_ network nsg rule create -g "$AZ_RG" --nsg-name "$NSG_NAME" -n ssh-from-my-ip \
    --priority 1000 --direction Inbound --access Allow --protocol Tcp \
    --source-address-prefixes "$ip/32" --destination-port-ranges 22 -o none
  echo "SSH allowed from $ip only"
}

case "${1:-}" in
  create)
    [ -f "$SSH_PUBLIC_KEY" ] || { echo "no SSH public key at $SSH_PUBLIC_KEY" >&2; exit 1; }
    az_ group create -n "$AZ_RG" -l "$AZ_LOCATION" --tags project=elt-bench -o none
    az_ vm create -g "$AZ_RG" -n "$VM_NAME" -l "$AZ_LOCATION" \
      --image "$VM_IMAGE" --size "$VM_SIZE" \
      --os-disk-size-gb "$VM_DISK_GB" --storage-sku StandardSSD_LRS \
      --os-disk-delete-option Delete --nic-delete-option Delete \
      --admin-username "$VM_USER" --ssh-key-values "$SSH_PUBLIC_KEY" \
      --nsg "$NSG_NAME" --nsg-rule NONE \
      --public-ip-address "$IP_NAME" --public-ip-sku Standard \
      --vnet-name "$VNET_NAME" --subnet default \
      --tags project=elt-bench -o table
    allow_ssh
    az_ vm auto-shutdown -g "$AZ_RG" -n "$VM_NAME" --time "$AUTO_SHUTDOWN_UTC" -o none
    echo "created. daily auto-shutdown at $AUTO_SHUTDOWN_UTC UTC. connect with: scripts/azure/vm.sh ssh"
    ;;
  stop)
    az_ vm deallocate -g "$AZ_RG" -n "$VM_NAME" -o none
    echo "deallocated: compute billing stopped, the disk is still billed"
    ;;
  resize)
    # Sizes that have worked in this subscription and region, with the public hourly price:
    #   Standard_D4s_v4    4 CPUs, 16 GB   $0.192   one rollout at a time
    #   Standard_D8s_v4    8 CPUs, 32 GB   $0.384
    #   Standard_D16s_v4  16 CPUs, 64 GB   $0.768   a group of four rollouts at once
    SIZE="${2:?size, e.g. Standard_D16s_v4}"
    STATE="$(az_ vm show -d -g "$AZ_RG" -n "$VM_NAME" --query powerState -o tsv)"
    if [[ "$STATE" != "VM deallocated" ]]; then
      echo "the VM is '$STATE'; stop it first (scripts/azure/vm.sh stop)" >&2; exit 1
    fi
    az_ vm resize -g "$AZ_RG" -n "$VM_NAME" --size "$SIZE" -o none
    echo "resized to $SIZE (still stopped; nothing is billed for compute until it is started)"
    ;;
  start)
    az_ vm start -g "$AZ_RG" -n "$VM_NAME" -o none
    echo "started"
    ;;
  auto-shutdown)
    TIME="${2:-$AUTO_SHUTDOWN_UTC}"
    [[ "$TIME" =~ ^([01][0-9]|2[0-3])[0-5][0-9]$ ]] || { echo "time as HHMM in UTC, e.g. 1230" >&2; exit 1; }
    az_ vm auto-shutdown -g "$AZ_RG" -n "$VM_NAME" --time "$TIME" -o none
    echo "the VM is deallocated daily at $TIME UTC (the usual time is $AUTO_SHUTDOWN_UTC)"
    ;;
  allow-ssh)
    allow_ssh
    ;;
  ssh)
    shift
    exec ssh "$VM_USER@$(vm_public_ip)" "$@"
    ;;
  status)
    az_ vm show -d -g "$AZ_RG" -n "$VM_NAME" \
      --query "{name:name, size:hardwareProfile.vmSize, state:powerState, publicIp:publicIps}" -o table
    ;;
  delete)
    # The group holds nothing but what `create` made, so deleting it removes everything at once.
    echo "deleting resource group $AZ_RG, which holds:"
    az_ resource list -g "$AZ_RG" --query "[].{name:name, type:type}" -o table
    az_ group delete -n "$AZ_RG" --yes
    echo "deleted resource group $AZ_RG and everything in it"
    ;;
  *)
    sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
