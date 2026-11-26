import os
os.environ["GST_PLUGIN_FEATURE_RANK"] = "vaapidecodebin:NONE"

import gi
gi.require_version("Gst", "1.0")

import hailo
import cv2
import numpy as np
import threading
import queue

from gi.repository import Gst
from vispy import app, scene

from hailo_apps.python.pipeline_apps.depth.depth_pipeline import GStreamerDepthApp
from hailo_apps.python.core.common.buffer_utils import (
    get_caps_from_pad,
    get_numpy_from_buffer,
)
from hailo_apps.python.core.common.hailo_logger import get_logger
from hailo_apps.python.core.gstreamer.gstreamer_app import app_callback_class


# Camera settings
HFOV = 66.0
VFOV = 41.0

# Point cloud settings
STRIDE = 4
MIN_DEPTH = 0.5
MAX_DEPTH = 5.0

logger = get_logger(__name__)
frame_queue = queue.Queue(maxsize=1)


class UserData(app_callback_class):
    pass


def app_callback(element, buffer, user_data):
    if buffer is None:
        return

    try:
        # Get Hailo depth output
        roi = hailo.get_roi_from_buffer(buffer)
        masks = roi.get_objects_typed(hailo.HAILO_DEPTH_MASK)

        if not masks:
            return

        depth = np.asarray(masks[0].get_data(), dtype=np.float32)
        depth = np.squeeze(depth)

        if depth.ndim != 2:
            return

        # Get original camera frame from the callback buffer
        fmt, width, height = get_caps_from_pad(
            element.get_static_pad("sink")
        )

        frame = get_numpy_from_buffer(
            buffer, fmt, width, height
        )

        if frame is None:
            return

        frame = np.asarray(frame)

        if fmt == "BGR":
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        elif fmt == "BGRx":
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        elif fmt == "RGBx":
            frame = frame[:, :, :3]

        # Resize camera image to match depth map
        h, w = depth.shape
        rgb = cv2.resize(frame, (w, h))

        # Normalize relative depth for visualization
        low, high = np.percentile(depth, [2, 98])
        if high <= low:
            return

        normalized = np.clip(
            (depth - low) / (high - low), 0, 1
        )

        # Pseudo-distance, NOT calibrated metres
        z = MAX_DEPTH - normalized * (
            MAX_DEPTH - MIN_DEPTH
        )

        # Camera intrinsics estimated from field of view
        fx = w / (2 * np.tan(np.radians(HFOV / 2)))
        fy = h / (2 * np.tan(np.radians(VFOV / 2)))

        cx = w / 2
        cy = h / 2

        # Downsample points
        ys, xs = np.mgrid[0:h:STRIDE, 0:w:STRIDE]

        zs = z[::STRIDE, ::STRIDE]

        x3 = (xs - cx) * zs / fx
        y3 = -(ys - cy) * zs / fy

        points = np.stack(
            [x3, y3, zs], axis=-1
        ).reshape(-1, 3)

        colors = (
            rgb[::STRIDE, ::STRIDE]
            .reshape(-1, 3) / 255.0
        )

        # Keep only finite points
        valid = np.isfinite(points).all(axis=1)

        points = points[valid]
        colors = colors[valid]

        # Keep only the newest frame
        if frame_queue.full():
            try:
                frame_queue.get_nowait()
            except queue.Empty:
                pass

        frame_queue.put_nowait((points, colors))

    except Exception:
        logger.exception("Point cloud callback failed")


def main():
    # VisPy display
    canvas = scene.SceneCanvas(
        keys="interactive",
        show=True,
        bgcolor="black",
        size=(1100, 800)
    )

    view = canvas.central_widget.add_view()
    view.camera = scene.TurntableCamera(
        fov=45,
        distance=7,
        elevation=20,
        azimuth=30
    )

    cloud = scene.visuals.Markers()
    view.add(cloud)

    axis = scene.visuals.XYZAxis()
    view.add(axis)

    def update(event):
        try:
            points, colors = frame_queue.get_nowait()

            cloud.set_data(
                points,
                face_color=colors,
                edge_color=None,
                size=4
            )

        except queue.Empty:
            pass

    timer = app.Timer(
        interval=1 / 30,
        connect=update,
        start=True
    )

    # Start exactly one Hailo depth application
    user_data = UserData()
    depth_app = GStreamerDepthApp(
        app_callback,
        user_data
    )

    threading.Thread(
        target=depth_app.run,
        daemon=True
    ).start()

    print("Starting live Hailo RGB point cloud...")
