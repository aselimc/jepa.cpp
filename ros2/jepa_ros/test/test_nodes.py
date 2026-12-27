"""The node executables. The failure cases need no weights; the end-to-end cases compare with the
command-line tools and are skipped unless these are set:

  JEPA_ROS_TEST_TOOLS        directory with jepa-embed and jepa-plan
  JEPA_ROS_TEST_IMAGES       two image files, separated by ':'
  JEPA_ROS_TEST_MODEL        GGUF of an image model with a CLS token
  JEPA_ROS_TEST_VIDEO_MODEL  GGUF of a V-JEPA 2 / 2.1 model
  JEPA_ROS_TEST_PLAN_MODEL   GGUF of an H-JEPA model
"""
import contextlib
import os
import re
import signal
import subprocess
import time

os.environ["ROS_DOMAIN_ID"] = str(1 + os.getpid() % 100)
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"

import numpy as np
import pytest
import rclpy
from jepa_msgs.msg import Feature
from jepa_msgs.srv import Plan
from sensor_msgs.msg import Image

RELIABLE = {"qos_overrides./image.subscription.reliability": "reliable"}   # the default may drop large images
BIN = os.environ["JEPA_ROS_BIN_DIR"]


def env(name):
    value = os.environ.get("JEPA_ROS_TEST_" + name)
    if not value:
        pytest.skip(f"JEPA_ROS_TEST_{name} is not set")
    return value


def command(executable, **params):
    return [os.path.join(BIN, executable), "--ros-args"] + [a for k, v in params.items() for a in ("-p", f"{k}:={v}")]


@pytest.mark.parametrize("executable", ["embed_node", "planner_node"])
@pytest.mark.parametrize("params, message", [({}, "'model' has to name"), ({"model": "/no/such.gguf"}, "cannot load /no/such.gguf")])
def test_missing_model(executable, params, message):
    r = subprocess.run(command(executable, **params), capture_output=True, text=True, timeout=60)
    assert r.returncode != 0
    assert message in r.stderr


@pytest.fixture
def ros():
    rclpy.init()
    node = rclpy.create_node("test_client")
    yield node
    node.destroy_node()
    rclpy.shutdown()


@contextlib.contextmanager
def running(tmp_path, executable, **params):
    """Start a node; yields a function that returns its log. It has to exit cleanly on SIGINT."""
    log = tmp_path / "node.log"
    with open(log, "w") as f:
        p = subprocess.Popen(command(executable, **params), stdout=f, stderr=f)
    try:
        yield log.read_text
        assert p.poll() is None, log.read_text()
        p.send_signal(signal.SIGINT)
        assert p.wait(timeout=60) == 0, log.read_text()
    finally:
        p.kill()
        p.wait()


def spin_until(node, done, timeout=120):
    end = time.time() + timeout
    while not done():
        assert time.time() < end, "timed out"
        rclpy.spin_once(node, timeout_sec=0.1)


def message(rgb, encoding="rgb8", pad=0, sec=1):
    h, w, _ = rgb.shape
    px = rgb if encoding == "rgb8" else rgb[:, :, ::-1]
    rows = np.concatenate([px.reshape(h, w * 3), np.full((h, pad), 255, np.uint8)], axis=1)
    m = Image(height=h, width=w, encoding=encoding, step=w * 3 + pad, data=rows.tobytes())
    m.header.stamp.sec = sec
    m.header.frame_id = "camera"
    return m


def tool(name, *args):
    r = subprocess.run([os.path.join(env("TOOLS"), name), *map(str, args)], capture_output=True, text=True, check=True)
    return r.stdout


def pixels(tmp_path, model):
    """The test images as the tools decode them, so that both sides start from the same pixels."""
    out = []
    for path in env("IMAGES").split(":"):
        tool("jepa-embed", "-m", model, "-i", path, "--dump-frames", tmp_path / "px.npy")
        out.append(np.load(tmp_path / "px.npy")[0])
    return out


def reference(tmp_path, model, frames, *args):
    np.save(tmp_path / "in.npy", np.stack(frames))
    tool("jepa-embed", "-m", model, "--frames-npy", tmp_path / "in.npy", "-o", tmp_path / "out.npy", *args)
    return np.load(tmp_path / "out.npy")[0]


def same(got, want, what):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    cosine = got @ want / np.linalg.norm(got) / np.linalg.norm(want)
    print(f"{what}: {got.size} values, max |diff| {np.abs(got - want).max():.3g}, cosine {cosine:.9f}")
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-3 * np.abs(want).max())


def test_embed(tmp_path, ros):
    model = env("MODEL")
    images = pixels(tmp_path, model)
    got = []
    ros.create_subscription(Feature, "/jepa_embed/feature", got.append, 10)
    pub = ros.create_publisher(Image, "/image", 1)
    with running(tmp_path, "embed_node", model=model, max_rate=0.0, **RELIABLE) as log:
        spin_until(ros, lambda: pub.get_subscription_count() and ros.count_publishers("/jepa_embed/feature"))
        bad = message(images[0], sec=9)
        bad.encoding = "yuv422"
        pub.publish(bad)
        spin_until(ros, lambda: "unsupported encoding 'yuv422'" in log())
        for i, (rgb, encoding, pad) in enumerate([(images[0], "rgb8", 0), (images[0], "rgb8", 13), (images[1], "bgr8", 5)]):
            pub.publish(message(rgb, encoding, pad, sec=i + 1))
            spin_until(ros, lambda: len(got) > i)
            f = got[i]
            assert (f.header.stamp.sec, f.header.frame_id, f.pooling) == (i + 1, "camera", "cls")
            same(f.data, reference(tmp_path, model, [rgb], "--pool", "cls"), f"{f.model} {encoding} pad {pad}")
        # A burst faster than the encoder: the newest image is always answered, the queue never grows.
        for sec in range(100, 200):
            pub.publish(message(images[0], sec=sec))
            time.sleep(0.001)
        spin_until(ros, lambda: got[-1].header.stamp.sec == 199)
        print(f"burst of 100 images: {len(got) - 3} encoded")
        assert len(got) - 3 < 100


def test_embed_clip(tmp_path, ros):
    model = env("VIDEO_MODEL")
    first = pixels(tmp_path, model)[0]
    frames = [np.roll(first, 16 * t, axis=1) for t in range(5)]
    got = []
    ros.create_subscription(Feature, "/jepa_embed/feature", got.append, 10)
    pub = ros.create_publisher(Image, "/image", 1)
    with running(tmp_path, "embed_node", model=model, max_rate=0.0, frames=4, **RELIABLE):
        spin_until(ros, lambda: pub.get_subscription_count() and ros.count_publishers("/jepa_embed/feature"))
        for t, frame in enumerate(frames):
            pub.publish(message(frame, sec=t))
            if t < 3:
                time.sleep(0.2)   # nothing to wait for until the window is full
            else:
                spin_until(ros, lambda: len(got) == t - 2)
                assert got[-1].header.stamp.sec == t
                same(got[-1].data, reference(tmp_path, model, frames[t - 3:t + 1], "--pool", "mean"), f"clip {t - 3}..{t}")


def test_image_model_refuses_a_clip():
    r = subprocess.run(command("embed_node", model=env("MODEL"), frames=2), capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "'frames' = 2 does not fit this model" in r.stderr


def test_plan(tmp_path, ros):
    model = env("PLAN_MODEL")
    obs, goal = pixels(tmp_path, model)
    client = ros.create_client(Plan, "/jepa_planner/plan")
    request = Plan.Request(observation=message(obs), goal=message(goal, "bgr8", 3))

    def call(r):
        future = client.call_async(r)
        spin_until(ros, future.done)
        return future.result()

    with running(tmp_path, "planner_node", model=model, samples="[20]", iterations="[20]"):
        spin_until(ros, client.service_is_ready)
        first, second = client.call_async(request), client.call_async(request)
        spin_until(ros, lambda: first.done() and second.done())
        results = sorted([first.result(), second.result()], key=lambda r: r.success)
        assert (results[0].success, results[0].message) == (False, "busy with another plan")
        got = results[1]
        assert got.success, got.message
        print("message:", repr(got.message), "costs:", list(got.costs))

        images = env("IMAGES").split(":")
        text = tool("jepa-plan", "-m", model, "--obs", images[0], "--goal", images[1], "--samples", 20, "--steps", 20)
        head, rows = text.split("level-1 actions, model units", 1)
        rows, raw = rows.split("raw environment actions")
        table = lambda s: np.array([line.split() for line in s.strip().splitlines()[1:]], dtype=float)
        rows, raw = table(rows), table(raw)
        assert (got.steps, got.action_dim) == rows.shape
        assert (got.environment_steps, got.environment_action_dim) == raw.shape
        same(got.normalized_actions, rows.ravel(), "normalised actions")
        same(got.environment_actions, raw.ravel(), "environment actions")
        costs = [float(c) for c in re.findall(r"cost (\S+)", head)][::-1]
        np.testing.assert_allclose(got.costs, costs, rtol=1e-3)
        print("environment action range:", min(got.environment_actions), max(got.environment_actions))

        bad = call(Plan.Request(observation=message(obs), goal=Image()))
        assert not bad.success and bad.message.startswith("goal: ") and not bad.normalized_actions
        bad = call(Plan.Request(observation=message(obs), goal=message(goal), horizons=[1]))
        assert not bad.success and "horizons" in bad.message
        bad = call(Plan.Request(observation=message(obs), goal=message(goal), step_budget=30, steps_taken=30, replan_interval=10))
        assert not bad.success and "step budget" in bad.message
        last = call(Plan.Request(observation=message(obs), goal=message(goal), step_budget=30, steps_taken=20, replan_interval=10))
        assert last.success and last.planned_horizons[-1] == 1 and np.isnan(last.costs[-1]), last.message   # the top level is done

        # It proposes; it does not publish.
        topics = {name for name, _ in ros.get_publisher_names_and_types_by_node("jepa_planner", "/")}
        assert topics <= {"/rosout", "/parameter_events"}


def test_planner_refuses_another_family():
    r = subprocess.run(command("planner_node", model=env("MODEL")), capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "not an H-JEPA model" in r.stderr
