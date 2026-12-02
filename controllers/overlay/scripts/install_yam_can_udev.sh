#!/bin/bash
# Pin the YAM arms' CAN interfaces to persistent names, keyed on adapter serial.
#
# gs_usb adapters (CANable and friends) enumerate as can0, can1, ... in whatever
# order the kernel finds them, so the arm-to-interface mapping can swap between
# boots. The stock robot configs address the arms as can_follow_r / can_follow_l
# instead; this script writes the udev rule that makes those names stick.
#
#   scripts/install_yam_can_udev.sh --list
#       Show every CAN interface with its adapter serial and USB path, so you can
#       tell which adapter is which (unplug one, run again).
#
#   scripts/install_yam_can_udev.sh --right <serial> --left <serial> [--rules /etc/udev/rules.d/80-yam-can.rules]
#       Write the rule (sudo), reload udev, and say how to apply it.
#
# Leader arms: pass --tleader-right / --tleader-left as well to name can_tleader_r
# / can_tleader_l, the interfaces scripts/setup_can_yam_bimanual_leader.sh expects.
set -e

RULES="/etc/udev/rules.d/80-yam-can.rules"
declare -A NAMES=()

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; }

list() {
    printf "%-10s %-30s %s\n" "interface" "adapter serial" "usb path"
    for dev in /sys/class/net/can*; do
        [ -e "$dev" ] || continue
        iface="$(basename "$dev")"
        usb="$(readlink -f "$dev/device")"
        serial="$(cat "$usb/../serial" 2>/dev/null || cat "$usb/serial" 2>/dev/null || echo '?')"
        printf "%-10s %-30s %s\n" "$iface" "$serial" "${usb#/sys/devices/}"
    done
}

if [ "$#" -eq 0 ]; then usage; exit 1; fi
while [ "$#" -gt 0 ]; do
    case "$1" in
        --list) list; exit 0 ;;
        --right) NAMES[can_follow_r]="$2"; shift 2 ;;
        --left) NAMES[can_follow_l]="$2"; shift 2 ;;
        --tleader-right) NAMES[can_tleader_r]="$2"; shift 2 ;;
        --tleader-left) NAMES[can_tleader_l]="$2"; shift 2 ;;
        --rules) RULES="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done
if [ "${#NAMES[@]}" -eq 0 ]; then echo "nothing to name: pass --right/--left serials" >&2; exit 1; fi

body="# YAM CAN adapters by serial number. Written by scripts/install_yam_can_udev.sh."$'\n'
for name in "${!NAMES[@]}"; do
    serial="${NAMES[$name]}"
    body+="SUBSYSTEM==\"net\", ACTION==\"add\", ATTRS{serial}==\"$serial\", NAME=\"$name\""$'\n'
done

echo "Writing $RULES:"
echo "$body"
printf "%s" "$body" | sudo tee "$RULES" > /dev/null
sudo udevadm control --reload-rules
echo
echo "Rule installed. Re-plug the adapters (or reboot) for the names to apply, then:"
echo "  scripts/setup_can_yam_followers.sh"
