#!/bin/sh
# Start a detached job and record its PID.  Usage: tools/launch.sh <name> <command...>
# Writes artifacts/v2_runs/pids/<name>.pid (PID of the job's own process).  Stop ONLY with: kill $(cat artifacts/v2_runs/pids/<name>.pid)
# Never kill a parent shell or match processes by name.
name="$1"; shift
dir=/home/hustar/Documents/Projects/RL_Pricing/artifacts/v2_runs/pids
mkdir -p "$dir"
setsid nohup "$@" > "$dir/$name.out" 2>&1 &
echo $! > "$dir/$name.pid"
echo "$name pid $(cat $dir/$name.pid)"
