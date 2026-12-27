# jepa_demo

A simulated robot reaches goals that are shown to it in a picture. At every tenth step the simulation sends a camera image and the
goal image to `jepa_planner/plan`, executes the first ten actions of the answer, and asks again. There is no other controller.

| `task` | robot | what the model gets | model ([GGUF](https://huggingface.co/jepacpp/h-jepa-GGUF)) |
|---|---|---|---|
| `cube` | UR5e arm with a gripper picks up a cube | one 224x224 camera image | `cube_hjepa_l3-seed42-f16.gguf` |
| `ant` | four-legged robot walks through a maze | one 64x64 camera image and its joint state, now and at the goal, but not its position | `ant_hjepa_l3-seed42-f16.gguf` |

The environments are [OGBench](https://github.com/seohongpark/ogbench) in MuJoCo, the ones the
[H-JEPA](https://github.com/kevinghst/H-JEPA) checkpoints were trained in. They come from pip and are only needed here:

```bash
pip install -r src/jepa.cpp/ros2/jepa_demo/requirements.txt
colcon build --base-paths src/jepa.cpp/ros2
. install/setup.sh
ros2 launch jepa_demo task.launch.py task:=cube model:=/path/to/cube_hjepa_l3-seed42-f16.gguf episodes:=[15,13,22] video:=cube.mp4
```

`video:=` needs `ffmpeg`. Without a display, set `MUJOCO_GL=egl`. `~/image` and `~/goal` publish what the planner was given.

## Reproduce

[`scripts/reproduce.sh`](scripts/reproduce.sh) downloads the models at a fixed revision, checks their hashes and repeats the runs:

```bash
reproduce.sh evaluate cube        # 22 of 50 solved on the machine this was written on
reproduce.sh film ant 0 1         # the video in the documentation
reproduce.sh film cube 15
reproduce.sh join jepa_demo_out/ant.mp4 jepa_demo_out/cube.mp4
```

[`scripts/make_tasks.py`](scripts/make_tasks.py) rebuilds `jepa_demo/data/`, or compares it with `--check`. These files hold the start
and goal states of the 50 evaluation tasks per environment, from the
[H-JEPA dataset](https://huggingface.co/datasets/jepa-world-models/h-jepa) (CC BY 4.0), reduced to the simulator state.
