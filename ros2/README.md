# ROS 2 packages

| package | contents |
|---|---|
| `jepa_msgs` | `msg/Feature`, `srv/Plan` |
| `jepa_ros` | `EmbedNode` (`sensor_msgs/Image` in, feature vector out) and `PlannerNode` (H-JEPA planner as a service), as components and as executables |
| [`jepa_demo`](jepa_demo/README.md) | a simulated robot that solves tasks with the planner node |

```bash
# in a workspace, with ROS 2 sourced
git clone --recursive https://github.com/aselimc/jepa.cpp src/jepa.cpp
colcon build --base-paths src/jepa.cpp/ros2
. install/setup.sh
ros2 launch jepa_ros jepa.launch.py model:=/path/to/model.gguf image:=/camera/image_raw
```

The planner returns proposed actions in the units of the environment its checkpoint was trained in. They are not
robot commands, and no node here publishes any.

Parameters, topics, the planner's output and the limits: [docs/ros2.md](../docs/ros2.md).
