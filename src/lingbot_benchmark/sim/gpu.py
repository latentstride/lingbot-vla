from __future__ import annotations

import subprocess
from threading import Event, Thread

from ..protocol import require


def egl_identity():
    from mujoco import GLContext
    from OpenGL.GL import GL_RENDERER, GL_VENDOR, glGetString

    context = GLContext(16, 16)
    try:
        context.make_current()
        vendor = (glGetString(GL_VENDOR) or b"").decode("utf-8")
        renderer = (glGetString(GL_RENDERER) or b"").decode("utf-8")
    finally:
        context.free()
    require(
        vendor.startswith("NVIDIA") and bool(renderer),
        f"Expected NVIDIA EGL, found {vendor} / {renderer}",
    )
    return {"gl_vendor": vendor, "gl_renderer": renderer}


def l4_sample():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        check=True,
        text=True,
        timeout=5,
    )
    lines = result.stdout.strip().splitlines()
    require(len(lines) == 1, "The Phase 1 smoke requires one visible GPU")
    name, memory = lines[0].rsplit(",", 1)
    require(name.strip() in ("L4", "NVIDIA L4"), "Phase 1 reservation requires Colab L4")
    return name.strip(), int(memory) * 1.048576


class DeviceMemory:
    def __init__(self, sample=l4_sample):
        self.sample = sample
        self.stop = Event()
        self.failure = None
        self.name = None
        self.base_mb = None
        self.peak_mb = None

    def __enter__(self):
        self.name, self.base_mb = self.sample()
        self.peak_mb = self.base_mb
        self.worker = Thread(target=self._poll, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *exception):
        self.stop.set()
        self.worker.join()

    def _poll(self):
        while not self.stop.wait(0.2):
            try:
                _, value = self.sample()
                self.peak_mb = max(self.peak_mb, value)
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                self.failure = error
                return

    def finish(self):
        self.stop.set()
        self.worker.join()
        if self.failure:
            raise ValueError("Device memory telemetry failed") from self.failure
        _, final = self.sample()
        self.peak_mb = max(self.peak_mb, final)
