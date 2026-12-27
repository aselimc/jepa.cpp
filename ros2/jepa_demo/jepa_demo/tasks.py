"""Two OGBench environments an H-JEPA checkpoint was trained in, behind one small interface.

The 50 start and goal states per task are the evaluation tasks of the H-JEPA release, reduced to the simulator state
(data/*.npz). The model gets image() and goal, and for the ant also proprio(). Everything else is for the viewer.
"""
from pathlib import Path

import mujoco
import numpy as np

DATA = Path(__file__).parent / "data"


class View:
    """A larger camera on the same simulation. Its picture never reaches the model."""

    def __init__(self, model, width, height, lookat, distance, azimuth, elevation):
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        self.renderer = mujoco.Renderer(model, height, width)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = lookat
        self.camera.distance, self.camera.azimuth, self.camera.elevation = distance, azimuth, elevation

    def picture(self, data, markers=()):
        self.renderer.update_scene(data, self.camera)
        scene = self.renderer.scene
        for kind, size, pos, rgba in markers:
            if scene.ngeom < scene.maxgeom:
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], kind, np.array(size, np.float64), np.array(pos, np.float64),
                                    np.eye(3).ravel(), np.array(rgba, np.float32))
                scene.ngeom += 1
        return self.renderer.render()


class Cube:
    """A UR5e arm picks up a cube. Success: the cube is within 4 cm of its place in the goal image."""

    title = "Pick up the cube"
    model_sees = "only the camera image"
    budget, interval = 30, 10             # environment steps per episode, and between two plans
    step_seconds, frames_per_step = 0.05, 6

    def __init__(self):
        from ogbench.manipspace.envs.cube_env import CubeEnv
        self.states = np.load(DATA / "cube.npz")
        self.env = CubeEnv(env_type="single", ob_type="states", mode="data_collection", width=224, height=224,
                           visualize_info=False)
        self.view = None

    def _look(self):   # the colours of the training data, which differ from OGBench's defaults
        m = self.env._model
        for name in ("ur5e/robotiq/black", "ur5e/robotiq/pad_gray"):
            m.mat(name).rgba[:3] = self.env._colors["purple"][:3]
        m.light("global").diffuse[:] = 0.7

    def reset(self, index):
        s, self.path = self.states, []
        self.env.reset(seed=index)
        self._look()
        self.target = s["target_pos"][index]
        self.env.set_state(s["goal_qpos"][index], np.zeros_like(s["qvel"][index]))
        self.goal, self.goal_proprio = self.image(), []
        self.env.set_state(s["qpos"][index], s["qvel"][index])
        self.view = self.view or View(self.env._model, 880, 720, (0, 0, 0), 0.62, 148, -20)
        self.view.camera.lookat[:] = (s["qpos"][index][-7:-4] + self.target) / 2 + (0, 0, 0.06)

    def image(self):
        return self.env.render(camera="front_pixels").copy()

    def proprio(self):
        return []

    def distance(self):
        return float(np.linalg.norm(self.env._data.joint("object_joint_0").qpos[:3] - self.target))

    def done(self):
        return self.distance() <= 0.04

    def step(self, action, on_frame=None):
        """One environment step; on_frame() is called frames_per_step times while the physics runs."""
        e = self.env
        whole, n = e._n_steps, self.frames_per_step if on_frame else 1
        e.set_control(np.asarray(action, dtype=np.float64))
        e.pre_step()
        for k in range(n):
            mujoco.mj_step(e._model, e._data, nstep=whole * (k + 1) // n - whole * k // n)
            if on_frame:
                on_frame()
        mujoco.mj_rnePostConstraint(e._model, e._data)
        e.post_step()

    def picture(self):
        ghost = (mujoco.mjtGeom.mjGEOM_BOX, (0.0205, 0.0205, 0.0205), self.target, (0.2, 0.9, 0.5, 0.35))
        return self.view.picture(self.env._data, [ghost])


class Ant:
    """A four-legged robot walks through a maze. Success: within 1 m of where the goal image was taken."""

    title = "Walk through the maze to the goal"
    model_sees = "the camera image and its joint state"
    budget, interval = 350, 10
    step_seconds, frames_per_step = 0.1, 1

    def __init__(self):
        from ogbench.locomaze.maze import make_maze_env
        self.states = np.load(DATA / "ant.npz")
        self.env = make_maze_env("ant", "maze", maze_type="medium", ob_type="pixels", width=64, height=64,
                                 camera_name="back", render_mode="rgb_array")
        self.env.reset(seed=0)
        self.sim = self.env.unwrapped
        x, y = 2.0 * (self.sim.maze_map.shape[1] - 3), 2.0 * (self.sim.maze_map.shape[0] - 3)
        self.view = View(self.sim.model, 880, 720, (x, y, 0), 34, 90, -62)

    def _settle(self, xy):
        qpos, qvel = self.sim.init_qpos.copy(), self.sim.init_qvel.copy()
        qpos[:2] = xy
        self.sim.set_state(qpos, qvel)
        for _ in range(5):   # as the reference evaluation does
            self.env.step(self.env.action_space.sample())

    def reset(self, index):
        self.env.reset(seed=index)
        self.env.action_space.seed(index)
        self.target = self.states["goal_xy"][index]
        self.sim.set_goal(goal_xy=self.target)
        self._settle(self.target)
        self.goal, self.goal_proprio = self.image(), self.proprio()
        self._settle(self.states["start_xy"][index])
        self.path = [self.sim.get_xy().copy()]

    def image(self):
        return self.sim.get_ob().copy()

    def proprio(self):
        return np.concatenate([self.sim.data.qpos[2:], self.sim.data.qvel]).astype(np.float32).tolist()

    def distance(self):
        return float(np.linalg.norm(self.sim.get_xy() - self.target))

    def done(self):
        return self.distance() <= 1.0

    def step(self, action, on_frame=None):
        self.env.step(np.clip(action, -1, 1))
        self.path.append(self.sim.get_xy().copy())
        if on_frame:
            on_frame()

    def picture(self):
        sphere, disc = mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CYLINDER
        marks = [(disc, (1.0, 0.03, 0), (*self.target, 0.05), (0.2, 0.9, 0.5, 0.6))]
        marks += [(sphere, (0.13, 0, 0), (*p, 0.12), (1.0, 0.75, 0.2, 0.9)) for p in self.path[::3]]
        return self.view.picture(self.sim.data, marks)


TASKS = {"cube": Cube, "ant": Ant}

