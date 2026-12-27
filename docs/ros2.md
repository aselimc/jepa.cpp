# ROS 2

Optional packages under [`ros2/`](https://github.com/aselimc/jepa.cpp/tree/main/ros2): `jepa_msgs` (interfaces), `jepa_ros` (nodes)
and `jepa_demo` ([a simulated robot](#demo-solving-tasks-in-simulation)). Nothing else in the repository depends on ROS.

| node | in | out |
|---|---|---|
| `embed_node`, component `jepa_ros::EmbedNode` | `image` (`sensor_msgs/Image`) | `~/feature` (`jepa_msgs/Feature`) |
| `planner_node`, component `jepa_ros::PlannerNode` | service `~/plan` (`jepa_msgs/Plan`): observation and goal image | the response: a proposed action sequence |

## Build

With ROS 2 sourced, from a workspace:

```bash
git clone --recursive https://github.com/aselimc/jepa.cpp src/jepa.cpp
rosdep install --from-paths src/jepa.cpp/ros2 --ignore-src -y
colcon build --base-paths src/jepa.cpp/ros2
. install/setup.sh
```

`--base-paths` is needed: from `src/`, colcon stops at the repository's own `CMakeLists.txt` and does not see the packages
below it. The build compiles the enclosing repository into the component library, so there is nothing else to install.

| `--cmake-args` | effect |
|---|---|
| `-DJEPA_NATIVE=OFF` | no `-march=native`: needed when the build machine is not the robot |
| `-DJEPA_CUDA=ON` | the CUDA backend, for `device` ≥ 0 |
| `-DJEPA_ROS_USE_INSTALLED=ON` | link a jepa found by [`find_package`](integration.md#find_package) instead. Build that one with `-DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=OFF` |

## Image features

```bash
ros2 launch jepa_ros jepa.launch.py model:=/path/to/lejepa-vits16-pretrain-in1k-f16.gguf image:=/camera/image_raw
ros2 topic echo /jepa_embed/feature
```

`Feature` carries the image's header, the model name, the pooling and the vector. It is what `jepa-embed` prints for the same
pixels.

| parameter | default | |
|---|---|---|
| `model` | | path of the GGUF; the node does not start without one it can load |
| `threads` | `0` | CPU threads per encode, 0 = all of them. Set it on a machine that runs anything else |
| `device` | `-1` | -1 = CPU, N = the N-th GPU |
| `pooling` | `""` | `mean`, `cls` or `lewm`; empty = `cls` if the model has a CLS token, else `mean` |
| `max_rate` | `10.0` | images accepted per second at most, 0.0 = no limit |
| `frames` | `1` | V-JEPA 2 / 2.1 and LeVJEPA: encode the last N accepted images as one clip |

Parameters are read once, at start-up. [`config/jepa.yaml`](https://github.com/aselimc/jepa.cpp/blob/main/ros2/jepa_ros/config/jepa.yaml)
lists them; pass your own copy with `params_file:=`.

- **Encodings.** `rgb8`, `bgr8` and `mono8`, with any row `step`. Others are ignored with a warning at most every 5 s.
- **Stale images are dropped.** Encoding runs on its own thread. One image at most waits for it, and a newer one
  takes its place, so no queue builds up behind a fast camera.
- **Clips** overlap: each accepted image produces a feature of the last `frames` ones, stamped with the newest. The frames are
  as far apart in time as `max_rate` and the camera make them. A change of image size starts a new clip.
- **Large images can get lost before they arrive.** The subscription is best effort, which matches every publisher, but the
  middleware may drop messages of several fragments. With the default Fast DDS on one test machine, 0 of 40 raw 1280x720 images
  arrived this way and all 40 with a reliable publisher and
  `-p qos_overrides./image.subscription.reliability:=reliable` (`/image` is the topic name after remapping). A
  reliable subscription does not match a best-effort publisher. Smaller images, or larger network buffers, help as well.

## H-JEPA planner

!!! danger "The result is a proposal in the training environment's units, not a robot command"
    The planner returns actions of the simulated or recorded environment its checkpoint was trained in: that environment's
    dimensions, order, scale and control rate. They mean nothing for another system, and a camera image that does not look like
    the training renders gives a plan all the same. Values are **not limited to the environment's valid range**.
    The node returns them to the caller and never publishes a velocity or joint command. Before anything moves, the
    mapping to your robot, its limits, collision checks and a stop are yours to provide.

```bash
ros2 launch jepa_ros jepa.launch.py planner_model:=/path/to/ant_hjepa_l3-seed42-f16.gguf
```

```python
import rclpy
from jepa_msgs.srv import Plan

rclpy.init()
node = rclpy.create_node("plan_client")
client = node.create_client(Plan, "/jepa_planner/plan")
client.wait_for_service()
request = Plan.Request(observation=observation, goal=goal)   # two sensor_msgs/Image
future = client.call_async(request)
rclpy.spin_until_future_complete(node, future)
plan = future.result()
print(plan.success, plan.message, plan.environment_steps, plan.environment_action_dim)
```

| response field | |
|---|---|
| `normalized_actions` | what `jepa_hjepa_plan` returns, `[steps, action_dim]`: z-scored with the training statistics, `frameskip` consecutive environment actions stacked in one row |
| `environment_actions` | the same plan with the z-score undone, `[environment_steps, environment_action_dim]`, one row per step of the training environment. Empty if the file carries no statistics |
| `costs` | final cost per level: the latent distance to the target that level was given, which below the top is a state the level above predicted. NaN for a level that was skipped. It does not say whether the plan works |
| `success`, `message` | `success` means a plan was computed. `message` is the reason it was not, or what was assumed |

- `horizons` in the request sets the planning horizon per level; empty takes the node's `horizons` parameter, or the defaults of
  `jepa-plan`. A loop that executes part of a plan and asks again passes `step_budget`, `steps_taken` and `replan_interval`, and the
  node shortens the horizons as the episode advances ([`jepa_hjepa_horizons`](api.md)).
- Models that also read proprioception take it raw in `proprio` and `goal_proprio`. Without them the training mean is used, and
  `message` says so.
- Parameters: `model`, `threads` and `device` as above, and the planner's own: `samples` ([100]), `iterations` ([90]), `cost_last_n`,
  `learning_rate`, `action_noise` and `action_cost_weight`. These take one value per level, level 1 first, and the last one counts for
  the levels above it: `-p samples:="[25,200]"`. Fewer samples and iterations are faster.
- `horizons` and `pre_decay_horizons` are parameters of the same form, and `goal_in_skipped_level` a single switch.
  [`jepa_demo/config`](https://github.com/aselimc/jepa.cpp/tree/main/ros2/jepa_demo/config) has the settings of two released models.
- One plan at a time: a request during another is refused with `busy with another plan`. A running plan cannot be
  cancelled, and shutdown waits for it.

## Demo: solving tasks in simulation

![A four-legged robot walks through a maze to the place shown in a goal picture, then a robot arm lifts a cube to match another one](assets/ros2-demo.webp)

[`jepa_demo`](https://github.com/aselimc/jepa.cpp/tree/main/ros2/jepa_demo) closes the loop around the planner node in MuJoCo: look, ask
`~/plan`, execute ten steps, look again. The goal is a picture, and no other controller is involved. The maze
robot also gets its joint state, now and at the goal, but not its position.

The video shows solved tasks: 0 and 1 of the maze at three times real speed, and 15 of the cube at a quarter of it. Pauses for
planning, 6 to 13 s each on a 4-core CPU, are cut. The maze was run with a quarter of the published samples: 3 of the 4 tasks
tried were solved, too few for a success rate.

With the cube model, 22 of the 50 evaluation tasks were solved this way on a CPU, with 200 level-2 samples. The H-JEPA paper
reports 60 % for this model with 800.

Its README has the commands and scripts that repeat the measurement and record videos.

## What was checked

The packages were built and run on ROS 2 Jazzy (RoboStack, Linux x86-64, CPU). `jepa_ros/test` covers the image
conversion, the dropping of stale work and the start-up errors without weights. With models at hand it also compares
the nodes with the command-line tools: `JEPA_ROS_TEST_*`, at the top of
[`test_nodes.py`](https://github.com/aselimc/jepa.cpp/blob/main/ros2/jepa_ros/test/test_nodes.py). The nodes have not been run on
a GPU, on another ROS distribution or on a robot.
