#!/usr/bin/env bash
# Laptop side of RoboSub keyboard teleop.
#
# Forwards the sub's NATS broker (port 4222) to localhost over SSH, then runs
# the RoboSub repo's manual/keyboard_local.py, which publishes key state every
# 50 ms. Start the sub side first: ~/RoboSub/teleop_up.sh (teleop_up.sh here).
#
#   ROBOSUB_DIR  RoboSub checkout holding src/manual/manual/keyboard_local.py
#                (default ~/Documents/repos/RoboSub; it must be recent enough
#                to have keyboard_local.py - older checkouts do not)
#   PYTHON       python with nats-py, dataclasses-json and pynput
#                (default: python3)
#   SUB          SSH host of the sub (default robosub-tether)
#
# macOS: the terminal needs Input Monitoring / Accessibility permission, or
# pynput sees no keys.
set -u
ROBOSUB_DIR="${ROBOSUB_DIR:-$HOME/Documents/repos/RoboSub}"
PYTHON="${PYTHON:-python3}"
SUB="${SUB:-robosub-tether}"
SRC="$ROBOSUB_DIR/src/manual"

if [ ! -f "$SRC/manual/keyboard_local.py" ]; then
    echo "!! $SRC/manual/keyboard_local.py not found." >&2
    echo "   Pull the RoboSub repo, or copy it from the sub:" >&2
    echo "   scp -r $SUB:RoboSub/src/manual $ROBOSUB_DIR/src/" >&2
    exit 1
fi

ssh -N -o ExitOnForwardFailure=yes -L 4222:localhost:4222 "$SUB" &
FWD=$!
trap 'kill $FWD 2>/dev/null' EXIT
sleep 2
PYTHONPATH="$SRC" "$PYTHON" "$SRC/manual/keyboard_local.py"
