#!/bin/bash
# Bring up the follower arms' CAN interfaces at 1 Mbit/s.
#
#   scripts/setup_can_yam_followers.sh                    # can_follow_l can_follow_r
#   scripts/setup_can_yam_followers.sh can0 can1          # any interface names
#   BITRATE=500000 scripts/setup_can_yam_followers.sh     # another bitrate
#
# The persistent names come from a udev rule keyed on each adapter's serial
# number; scripts/install_yam_can_udev.sh writes one. Idempotent: an interface
# already up at the requested bitrate is left alone.
set -e

BITRATE="${BITRATE:-1000000}"
if [ "$#" -gt 0 ]; then
    INTERFACES=("$@")
else
    INTERFACES=(can_follow_l can_follow_r)
fi

for iface in "${INTERFACES[@]}"; do
    if ! ip link show "$iface" &> /dev/null; then
        echo "ERROR: $iface not found. Is the adapter plugged in, and does a udev rule" >&2
        echo "       give it this name? See scripts/install_yam_can_udev.sh." >&2
        exit 1
    fi
    details="$(ip -details link show "$iface")"
    if grep -q "state UP" <<< "$details" && grep -q "bitrate $BITRATE" <<< "$details"; then
        echo "  $iface already UP @ $BITRATE"
        continue
    fi
    sudo ip link set "$iface" down 2>/dev/null || true
    sudo ip link set "$iface" type can bitrate "$BITRATE"
    sudo ip link set "$iface" up
    if ip link show "$iface" | grep -q "state UP"; then
        echo "  $iface UP @ $BITRATE"
    else
        echo "ERROR: could not bring up $iface" >&2
        exit 1
    fi
done

echo
ip -brief link show | grep can
