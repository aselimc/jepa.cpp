"""Records an episode as a video: the scene, what the model sees, the goal image and the distance to it."""
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, SIDE, FPS = 1280, 720, 400, 30
PAGE, CARD, LINE, INK, MUTED, BLUE, GREEN = "#0d1117", "#151b23", "#3d444d", "#f0f6fc", "#9198a1", "#338ced", "#0aac23"


class Film:
    def __init__(self, path, task):
        self.task = task
        self.font = {n: ImageFont.load_default(n) for n in (15, 17, 20, 26, 40)}
        self.out = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
        self.speed = task.frames_per_step and task.step_seconds * FPS / task.frames_per_step

    def start(self, index):
        self.index, self.distances, self.plans, self.seconds, self.reached = index, [], 0, 0.0, False
        self.hold(self.compose("The goal is a picture"), 1.2)

    def planned(self, plans, seconds):
        self.plans, self.seconds = plans, seconds

    def frame(self):
        self.reached = self.reached or self.task.done()
        self.write(self.compose(*(("Goal reached", GREEN) if self.reached else ("Running",))))

    def finish(self, solved):
        self.hold(self.compose("Goal reached" if solved else "Not reached in time", GREEN if solved else MUTED), 1.5)

    def close(self):
        self.out.stdin.close()
        if self.out.wait():
            raise RuntimeError("ffmpeg failed")

    def write(self, image):
        self.out.stdin.write(image.tobytes())

    def hold(self, image, seconds):
        for _ in range(int(seconds * FPS)):
            self.write(image)

    def compose(self, status, colour=BLUE):
        t = self.task
        self.distances.append(t.distance())
        page = Image.new("RGB", (W, H), PAGE)
        page.paste(Image.fromarray(t.picture()), (0, 0))
        d, x = ImageDraw.Draw(page), W - SIDE + 20

        def text(x, y, s, size, fill=INK, anchor="la"):
            d.text((x, y), s, font=self.font[size], fill=fill, anchor=anchor)

        text(x, 22, "jepa.cpp + ROS 2", 26)
        text(x, 56, t.title, 20, MUTED)
        for k, (label, picture) in enumerate((("The robot's camera", t.image()), ("Goal picture", t.goal))):
            page.paste(Image.fromarray(picture).resize((172, 172), Image.NEAREST), (x + k * 188, 126))
            text(x + k * 188, 100, label, 17)
        text(x, 308, f"The model gets {t.model_sees}.", 15, MUTED)

        d.rounded_rectangle((x, 344, W - 20, 414), 10, fill=CARD)
        d.ellipse((x + 18, 372, x + 32, 386), fill=colour)
        text(x + 44, 379, status, 26, anchor="lm")

        text(x, 436, "Distance to the goal", 17)
        text(W - 20, 436, f"{self.distances[-1]:.1f} m" if self.distances[0] > 1 else f"{100 * self.distances[-1]:.0f} cm", 17, anchor="ra")
        top, bottom, full = 468, 580, max(self.distances) * 1.05
        d.line((x, bottom, W - 20, bottom), fill=LINE, width=1)
        total = t.budget * t.frames_per_step + 2
        points = [(x + (SIDE - 40) * i / total, bottom - (bottom - top) * v / full) for i, v in enumerate(self.distances)]
        if len(points) > 1:
            d.line(points, fill=BLUE, width=3, joint="curve")
        px, py = points[-1]
        d.ellipse((px - 5, py - 5, px + 5, py + 5), fill=BLUE)

        text(x, 604, f"Plan {self.plans}: {self.seconds:.0f} s on a CPU, cut here" if self.plans else "Planning", 17, MUTED)
        text(x, 632, f"H-JEPA, 3 levels. Simulation, {self.speed:.2g}x speed.", 17, MUTED)
        text(x, 660, f"Task {self.index} of the H-JEPA evaluation set.", 17, MUTED)
        return page
