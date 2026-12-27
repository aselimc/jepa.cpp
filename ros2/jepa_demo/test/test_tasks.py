"""Skipped without mujoco and ogbench, which are not ROS dependencies."""
import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
pytest.importorskip("mujoco")
pytest.importorskip("ogbench")
from jepa_demo.tasks import TASKS  # noqa: E402


@pytest.mark.parametrize("name, size, action, proprio", [("cube", 224, 5, 0), ("ant", 64, 8, 27)])
def test_task(name, size, action, proprio):
    task = TASKS[name]()
    task.reset(0)
    assert task.image().shape == task.goal.shape == (size, size, 3)
    assert len(task.proprio()) == len(task.goal_proprio) == proprio
    assert not np.array_equal(task.image(), task.goal)
    before, frames = task.image(), []
    assert not task.done()
    for _ in range(3):
        task.step(np.ones(action), lambda: frames.append(0))
    assert len(frames) == 3 * task.frames_per_step
    assert not np.array_equal(task.image(), before)
    task.reset(0)
    assert np.abs(task.image().astype(int) - before.astype(int)).mean() < 1
