# SPDX-License-Identifier: Apache-2.0
"""Stream a ZED's left rectified RGB and depth into shared memory, for a process that cannot import pyzed.

Run under an interpreter that has the ZED SDK's pyzed (and the numpy it was built
against -- pyzed 4.x needs numpy 1.x, which RoboSimStudio's own environment is
not); :class:`~robosimstudio_gap.real.cameras.RealSenseRig` starts it for a rig
camera of ``kind: zed`` and reads the frames back.

Standalone on purpose: stdlib + numpy + pyzed only, nothing from this package.

Protocol: once the camera is open and one frame is in, one JSON line on stdout --
``{"ready": true, "shm": name, "width": w, "height": h, "fx": .., "fy": .., "cx": ..,
"cy": .., "serial": ..}`` -- then frames into the shared block::

    [0:8)   uint64 seq     odd while a frame is being written, even when it is whole
    [8:16)  float64 time   wall clock of the frame
    [64:..) uint8  rgb     h*w*3, RGB
    [...]   float32 depth  h*w, metres, 0 = no reading

Exits (unlinking the block) on SIGTERM/SIGINT or when stdin closes, so a parent
that dies takes it down.

``--depth ffs`` replaces the SDK's stereo with NVlabs Fast-FoundationStereo on the
SDK's own rectified left/right pair (inference as in raiden's
``raiden/depth/ffs.py``): the SDK then computes no depth at all, and each
published RGB/depth pair is one grab. Classic stereo on the chrome grab bar put
4.5% of the tube's interior pixels more than 25 mm off it; a learned matcher is
what a reflective surface needs. Needs torch, timm, omegaconf and the FFS clone.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from multiprocessing import shared_memory

import numpy as np

HEADER = 64


class _FFS:
    """Fast-FoundationStereo on a rectified pair -> depth [m], 0 where invalid."""

    def __init__(self, args: argparse.Namespace, fx: float, baseline_m: float) -> None:
        import torch  # noqa: PLC0415

        if not args.ffs_dir or not args.ffs_ckpt:
            raise SystemExit("--depth ffs needs --ffs-dir and --ffs-ckpt")
        sys.path.insert(0, args.ffs_dir)
        from core.utils.utils import InputPadder  # noqa: PLC0415

        self.torch, self.InputPadder = torch, InputPadder
        # The checkpoint is a whole serialized model, not a state dict.
        self.model = torch.load(args.ffs_ckpt, map_location="cpu", weights_only=False).cuda().eval()
        self.scale, self.iters = float(args.ffs_scale), int(args.ffs_iters)
        self.fx, self.baseline = float(fx), float(baseline_m)
        print(f"[zed_server] FFS loaded: {args.ffs_ckpt} (scale {self.scale}, {self.iters} iters, "
              f"fx {self.fx:.1f} px, baseline {self.baseline * 1000.0:.1f} mm)", file=sys.stderr, flush=True)

    def depth(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
        import cv2  # noqa: PLC0415

        torch = self.torch
        h, w = left_bgr.shape[:2]
        sh, sw = int(round(h * self.scale)), int(round(w * self.scale))

        def tensor(bgr: np.ndarray):
            rgb = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2RGB).astype(np.float32)
            if self.scale != 1.0:
                rgb = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_LINEAR)
            return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).cuda()

        left_t, right_t = tensor(left_bgr), tensor(right_bgr)
        padder = self.InputPadder(left_t.shape, divis_by=32, force_square=False)
        left_t, right_t = padder.pad(left_t, right_t)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            disp = self.model.forward(left_t, right_t, iters=self.iters, test_mode=True, optimize_build_volume="pytorch1")
        disp = padder.unpad(disp.float()).cpu().numpy().reshape(sh, sw).clip(0, None).astype(np.float32)
        # Pixels whose match falls off the right image's edge are occluded.
        disp[(np.arange(sw, dtype=np.float32)[None, :] - disp) < 0] = 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(disp > 0.5, (self.fx * self.scale) * self.baseline / disp, 0.0).astype(np.float32)
        if self.scale != 1.0:
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST)
        return d


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serial", type=int, default=0)
    parser.add_argument("--shm", required=True)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--resolution", default="HD720")
    parser.add_argument("--depth-mode", default="ULTRA", help="NEURAL needs cuDNN/TensorRT this machine lacks")
    parser.add_argument("--min-m", type=float, default=0.0)
    parser.add_argument("--max-m", type=float, default=0.0)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--depth", default="sdk", choices=("sdk", "ffs"), help="who computes depth")
    parser.add_argument("--ffs-dir", default="", help="the Fast-FoundationStereo clone")
    parser.add_argument("--ffs-ckpt", default="", help="a serialized FFS checkpoint (*.pth)")
    parser.add_argument("--ffs-scale", type=float, default=0.5, help="input resize for FFS (0.5: 640x360 from HD720)")
    parser.add_argument("--ffs-iters", type=int, default=8)
    args = parser.parse_args()

    import pyzed.sl as sl  # noqa: PLC0415

    camera = sl.Camera()
    init = sl.InitParameters()
    init.camera_resolution = getattr(sl.RESOLUTION, args.resolution)
    init.camera_fps = int(args.fps)
    init.depth_mode = getattr(sl.DEPTH_MODE, "NONE" if args.depth == "ffs" else args.depth_mode)
    init.coordinate_units = sl.UNIT.METER
    # The SDK's own open retries need ~5 s including a device reboot; its 5 s
    # default budget times out (yam-bimanual-calib env.sh, "LOW USB BANDWIDTH").
    init.open_timeout_sec = 20.0
    if args.serial:
        init.set_from_serial_number(int(args.serial))
    status = camera.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        print(json.dumps({"ready": False, "error": str(status)}), flush=True)
        return 1

    info = camera.get_camera_information()
    params = info.camera_configuration.calibration_parameters
    calib = params.left_cam
    stereo = _FFS(args, float(calib.fx), float(params.get_camera_baseline())) if args.depth == "ffs" else None
    width, height = int(calib.image_size.width), int(calib.image_size.height)
    size = HEADER + width * height * 3 + width * height * 4
    block = shared_memory.SharedMemory(name=args.shm, create=True, size=size)
    seq = np.ndarray((1,), dtype=np.uint64, buffer=block.buf, offset=0)
    stamp = np.ndarray((1,), dtype=np.float64, buffer=block.buf, offset=8)
    rgb_out = np.ndarray((height, width, 3), dtype=np.uint8, buffer=block.buf, offset=HEADER)
    depth_out = np.ndarray((height, width), dtype=np.float32, buffer=block.buf, offset=HEADER + width * height * 3)
    seq[0] = 0

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    threading.Thread(target=lambda: (sys.stdin.read(), stop.set()), daemon=True).start()

    runtime = sl.RuntimeParameters()
    image, right, depth = sl.Mat(), sl.Mat(), sl.Mat()
    frames = 0
    announced = False
    try:
        while not stop.is_set():
            if camera.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                time.sleep(0.005)
                continue
            frames += 1
            if frames <= args.warmup:
                continue
            camera.retrieve_image(image, sl.VIEW.LEFT)
            bgra = image.get_data()
            if stereo is not None:
                camera.retrieve_image(right, sl.VIEW.RIGHT)
                d = stereo.depth(bgra[:, :, :3], right.get_data()[:, :, :3])
            else:
                camera.retrieve_measure(depth, sl.MEASURE.DEPTH)
                d = np.array(depth.get_data(), dtype=np.float32, copy=True)
            bad = ~np.isfinite(d) | (d <= 0.0)
            if args.min_m > 0.0:
                bad |= d < args.min_m
            if args.max_m > 0.0:
                bad |= d > args.max_m
            d[bad] = 0.0
            seq[0] += 1
            rgb_out[...] = bgra[:, :, 2::-1]
            depth_out[...] = d
            stamp[0] = time.time()
            seq[0] += 1
            if not announced:
                print(json.dumps({
                    "ready": True, "shm": args.shm, "width": width, "height": height,
                    "fx": float(calib.fx), "fy": float(calib.fy), "cx": float(calib.cx), "cy": float(calib.cy),
                    "serial": int(info.serial_number), "depth": args.depth,
                }), flush=True)
                announced = True
    finally:
        camera.close()
        block.close()
        block.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
