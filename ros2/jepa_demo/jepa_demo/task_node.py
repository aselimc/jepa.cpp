"""Solve simulated tasks with the planner node: look, ask ~/plan, execute the first actions, look again."""
import time

import numpy as np
import rclpy
from jepa_msgs.srv import Plan
from rclpy.node import Node
from sensor_msgs.msg import Image

from .film import Film
from .tasks import TASKS


class TaskNode(Node):
    def __init__(self):
        super().__init__("jepa_task")
        name = self.declare_parameter("task", "cube").value
        if name not in TASKS:
            raise ValueError(f"task has to be one of {sorted(TASKS)}")
        self.episodes = self.declare_parameter("episodes", [0]).value
        video = self.declare_parameter("video", "").value
        self.task = TASKS[name]()
        self.film = Film(video, self.task) if video else None
        self.client = self.create_client(Plan, "/jepa_planner/plan")
        self.camera = self.create_publisher(Image, "~/image", 1)
        self.goal = self.create_publisher(Image, "~/goal", 1)

    def message(self, picture):
        h, w = picture.shape[:2]
        m = Image(height=h, width=w, encoding="rgb8", step=3 * w, data=picture.tobytes())
        m.header.stamp = self.get_clock().now().to_msg()
        return m

    def plan(self, step):
        t = self.task
        request = Plan.Request(
            observation=self.message(t.image()), goal=self.message(t.goal), proprio=t.proprio(), goal_proprio=t.goal_proprio,
            step_budget=t.budget, steps_taken=step, replan_interval=t.interval)
        self.camera.publish(request.observation)
        self.goal.publish(request.goal)
        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        answer = future.result()
        if answer is None or not answer.success:
            raise RuntimeError(f"no plan: {answer.message if answer else future.exception()}")
        if not answer.environment_steps:
            raise RuntimeError("the model file carries no action statistics")
        return np.reshape(answer.environment_actions, (answer.environment_steps, answer.environment_action_dim)), answer

    def episode(self, index):
        """The environment step at which the task was solved, or None."""
        t = self.task
        t.reset(index)
        if self.film:
            self.film.start(index)
        step, plans, seconds, solved = 0, 0, 0.0, None
        while step < t.budget and solved is None:
            started = time.monotonic()
            actions, answer = self.plan(step)
            seconds, plans = seconds + time.monotonic() - started, plans + 1
            self.get_logger().info(f"task {index}, step {step}: planned with horizons {list(answer.planned_horizons)}, "
                                   f"{t.distance():.2f} m to go")
            if self.film:
                self.film.planned(plans, seconds / plans)
            for action in actions[:t.interval]:
                t.step(action, self.film.frame if self.film else None)
                step += 1
                if solved is None and t.done():
                    solved = step
                if solved and not self.film:   # a film shows the rest of this plan
                    break
        if self.film:
            self.film.finish(solved)
        self.get_logger().info(f"task {index}: " + (f"solved in {solved} steps" if solved else "not solved") +
                               f", {plans} plans of {seconds / plans:.1f} s")
        return solved

    def run(self):
        self.get_logger().info("waiting for the planner")
        self.client.wait_for_service()
        results = [self.episode(int(i)) for i in self.episodes]
        self.get_logger().info(f"solved {sum(r is not None for r in results)} of {len(results)} tasks")
        if self.film:
            self.film.close()


def main():
    rclpy.init()
    node = None
    try:
        node = TaskNode()
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        if node:
            node.destroy_node()
        rclpy.try_shutdown()
