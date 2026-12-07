"""Render pose results with OpenCV; no dependency on the legacy solutions API."""

import cv2
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarksConnections

POSE_CONNECTIONS = PoseLandmarksConnections.POSE_LANDMARKS


def draw_skeleton(frame: np.ndarray, result: vision.PoseLandmarkerResult) -> None:
    """Draw visible joints and their connections directly onto the BGR frame."""
    height, width = frame.shape[:2]
    for landmarks in result.pose_landmarks:
        points = {}
        for index, landmark in enumerate(landmarks):
            visibility = landmark.visibility if landmark.visibility is not None else 1.0
            presence = landmark.presence if landmark.presence is not None else 1.0
            if min(visibility, presence) < 0.5:
                continue
            if 0 <= landmark.x < 1 and 0 <= landmark.y < 1:
                points[index] = (int(landmark.x * width), int(landmark.y * height))

        for connection in POSE_CONNECTIONS:
            if connection.start in points and connection.end in points:
                cv2.line(
                    frame, points[connection.start], points[connection.end],
                    (0, 220, 0), 2, cv2.LINE_AA,
                )
        for point in points.values():
            cv2.circle(frame, point, 4, (0, 180, 255), -1, cv2.LINE_AA)


def draw_status(frame: np.ndarray, fps: float, pose_detected: bool) -> None:
    """Draw readable status text over light or dark backgrounds."""
    lines = (
        f"FPS: {fps:.1f}",
        "Pose detected" if pose_detected else "No pose - step into view",
        "Press Q to quit",
    )
    for row, text in enumerate(lines):
        origin = (12, 28 + row * 28)
        for color, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, color, thickness, cv2.LINE_AA)
