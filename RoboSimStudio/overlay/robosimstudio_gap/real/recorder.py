# SPDX-License-Identifier: Apache-2.0
"""Save a run's camera streams to video: one ``<camera>.mp4`` per camera.

Samples the frames the studio already holds at a fixed rate (it opens no
camera); ffmpeg encodes in its own process.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class CameraRecorder:
    def __init__(self, cameras: Any, directory: Path, *, fps: float = 15.0) -> None:
        self.cameras = cameras
        self.directory = Path(directory)
        self.fps = float(fps)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="camera-recorder", daemon=True)

    def start(self) -> CameraRecorder:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._thread.start()
        return self

    def stop(self) -> list[Path]:
        self._stop.set()
        self._thread.join(timeout=15.0)
        return sorted(self.directory.glob("*.mp4"))

    def _loop(self) -> None:
        import imageio_ffmpeg  # noqa: PLC0415

        writers: dict[str, Any] = {}
        try:
            while not self._stop.wait(1.0 / self.fps):
                for name, frame in self.cameras.frames().items():
                    rgb = np.ascontiguousarray(np.asarray(frame["rgb"])[..., :3], dtype=np.uint8)
                    if name not in writers:
                        writers[name] = imageio_ffmpeg.write_frames(
                            str(self.directory / f"{name}.mp4"), (rgb.shape[1], rgb.shape[0]),
                            fps=self.fps, codec="libx264", quality=None, macro_block_size=2,
                            output_params=["-preset", "veryfast", "-crf", "23"],
                        )
                        writers[name].send(None)
                    writers[name].send(rgb)
        except Exception:  # noqa: BLE001 -- a failed recording must not take the run down
            logger.exception("camera recording failed")
        finally:
            for writer in writers.values():
                try:
                    writer.close()
                except Exception:  # noqa: BLE001
                    logger.exception("closing a video failed")
