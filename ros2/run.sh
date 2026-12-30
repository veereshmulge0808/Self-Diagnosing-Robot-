#!/bin/bash
# Builds the ROS 2 package and runs one mission inside the official ROS 2 Jazzy container. Nothing is installed on the computer.
#   ./run.sh                                        dead back left knee motor, building 1003
#   ./run.sh problem:="path blocked" speed:=2.0     any argument of the launch file
set -e
project="$(cd "$(dirname "$0")/.." && pwd)"
site="$project/.venv/lib/python3.12/site-packages"
work="$project/ros2/.work"
mkdir -p "$work"
arguments=""
for a in "$@"; do arguments+=" $(printf '%q' "$a")"; done
exec docker run --rm -i --name get_home_robot --user "$(id -u):$(id -g)" -e HOME="$work" -e ROBOT_CODE="${CODE:-$project/robot}" -e PYTHONPATH="$site" -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=2 -e PYTHONUNBUFFERED=1 -e PYTHONWARNINGS=ignore \
  -v "$project:$project" -w "$work" ros:jazzy-ros-base bash -c "
    source /opt/ros/jazzy/setup.bash
    PYTHONPATH=\${PYTHONPATH#$site:} ; PYTHONPATH=\${PYTHONPATH%:$site}
    colcon --log-base log build --base-paths ../get_home_robot > build.log 2>&1 || { cat build.log; exit 1; }
    source install/setup.bash
    export PYTHONPATH=\$PYTHONPATH:$site
    ${RUN:-ros2 launch get_home_robot mission.launch.py$arguments}"
