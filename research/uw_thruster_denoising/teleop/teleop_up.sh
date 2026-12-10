#!/usr/bin/env bash
# Sub side of keyboard teleop: NATS broker + hardware.py + manual keyboard node,
# each in its own tmux window of session cpu_robosub_teleop.
# Copy to the sub as ~/RoboSub/teleop_up.sh (it uses the RoboSub repo there).
#   ~/RoboSub/teleop_up.sh        start
#   ~/RoboSub/teleop_up.sh down   stop everything and send neutral PWM
set -u
S=cpu_robosub_teleop
R="$HOME/RoboSub"
ENV='source ~/miniforge3/etc/profile.d/conda.sh && conda activate robosub && source ~/RoboSub/install/setup.bash && export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=0'
STOP="1500 1500 1500 1500 1500 1500 1500 1500"

if [ "${1:-}" = "down" ]; then
    tmux send-keys -t $S:keyboard C-c 2>/dev/null
    tmux send-keys -t $S:hardware C-c 2>/dev/null
    sleep 4
    tmux send-keys -t $S:nats C-c 2>/dev/null
    sleep 1
    # Teensy keeps the last PWM: force neutral once the arduino node is gone
    ~/miniforge3/envs/whisper_ivc/bin/python - <<EOF
import serial, time
s = serial.Serial("/dev/ttyACM_teensy", 9600, timeout=0.1)
for _ in range(3): s.write(b"$STOP\n"); s.flush(); time.sleep(0.1)
print("neutral PWM sent")
EOF
    tmux kill-session -t $S 2>/dev/null
    exit 0
fi

if tmux has-session -t $S 2>/dev/null; then echo "$S already running"; tmux ls; exit 1; fi
if pgrep -f "hardware.arduino|lib/hardware/arduino|ros2 launch main" >/dev/null; then
    echo "!! a ROS stack is already running - stop it first"; exit 1
fi

tmux new -d -s $S -n nats -c "$R"
tmux send-keys -t $S:nats "cd $R && tools/bin/nats-server" C-m
sleep 1
tmux new-window -d -t $S -n hardware -c "$R"
tmux send-keys -t $S:hardware "$ENV && cd $R && ros2 launch main hardware.py" C-m
sleep 6
tmux new-window -d -t $S -n keyboard -c "$R"
tmux send-keys -t $S:keyboard "$ENV && cd $R && ros2 run manual keyboard" C-m
sleep 5
for w in nats hardware keyboard; do
    echo "=== $w"; tmux capture-pane -t $S:$w -p | grep -v '^$' | tail -4
done
echo
echo "laptop: research/uw_thruster_denoising/teleop/keyboard_teleop.sh   |   stop: ~/RoboSub/teleop_up.sh down"
