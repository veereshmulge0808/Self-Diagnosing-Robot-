"""Makes pictures and films of a robot."""
import subprocess
import mujoco
import numpy as np
from sim import FULL


class Film:
    def __init__(self, path, model, width=1280, height=720, fps=25):
        self.path, self.model, self.data = path, model, mujoco.MjData(model)
        self.size = width, height
        self.painter = mujoco.Renderer(model, height, width, max_geom=2000)
        self.eye = mujoco.MjvCamera()
        self.eye.distance, self.eye.azimuth, self.eye.elevation = 1.1, 130, -22
        self.eye.lookat[:] = 0, 0, .1
        self.show = mujoco.MjvOption()
        self.out = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                                     "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE) if path else None

    def picture(self, state, model=None, follow=.15):
        """Draws one moment. The camera follows the robot smoothly."""
        model = model or self.model
        mujoco.mj_setState(model, self.data, state, FULL)
        mujoco.mj_forward(model, self.data)
        self.eye.lookat[:2] += follow * (state[1:3] - self.eye.lookat[:2])
        self.painter._model = model                     # the same robot, but with its own damage and world
        self.show.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = model.tendon_stiffness[0] > 0          # the rope is only drawn while it pulls
        self.painter.update_scene(self.data, self.eye, self.show)
        return self.painter.render()

    def add(self, image):
        self.out.stdin.write(np.ascontiguousarray(image).tobytes())

    def close(self):
        if self.out:
            self.out.stdin.close()
            self.out.wait()
