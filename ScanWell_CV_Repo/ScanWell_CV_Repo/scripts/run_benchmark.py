"""Reproducible synthetic kinematic benchmark for ScanWell CV.

Evaluates geometric posture classification (standing, seated/bent-knees, upright,
horizontal, leaning) and temporal fall-detection state-machine behavior without
requiring a live webcam or MediaPipe model download. Generates:
  - Event-level confusion matrix & precision/recall/F1 metrics
  - Sample CSV event log (logs/benchmark_events.csv)
  - Annotated OpenCV skeleton frames (benchmark_outputs/*.png)
  - JSON summary for plotting (benchmark_outputs/benchmark_summary.json)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scanwell.analysis import Monitor, Observation, extract_observation  # noqa: E402


# Minimal MediaPipe-compatible skeleton connections for synthetic frame rendering
SKELETON_EDGES = (
    (11, 12), (11, 23), (12, 24), (23, 24),  # torso
    (11, 13), (13, 15), (12, 14), (14, 16),  # arms
    (23, 25), (25, 27), (24, 26), (26, 28),  # legs
    (0, 11), (0, 12),                        # head/neck proxy
)


def make_landmarks(coords: dict[int, tuple[float, float]], vis: float = 0.95):
    """Build a 33-landmark list compatible with extract_observation."""
    pts = [SimpleNamespace(x=0.5, y=0.5, visibility=0.0, presence=0.0) for _ in range(33)]
    for idx, (x, y) in coords.items():
        pts[idx] = SimpleNamespace(x=x, y=y, visibility=vis, presence=vis)
    return pts


def posture_template(kind: str, offset_x: float = 0.0, offset_y: float = 0.0) -> dict[int, tuple[float, float]]:
    """Return normalized (x, y) coordinates for canonical posture prototypes."""
    if kind == "STANDING":
        base = {
            0: (0.50, 0.14),
            11: (0.44, 0.25), 12: (0.56, 0.25),
            13: (0.41, 0.37), 14: (0.59, 0.37),
            15: (0.40, 0.49), 16: (0.60, 0.49),
            23: (0.45, 0.50), 24: (0.55, 0.50),
            25: (0.45, 0.70), 26: (0.55, 0.70),
            27: (0.45, 0.90), 28: (0.55, 0.90),
        }
    elif kind == "BENT KNEES / SEATED":
        # Upright torso, knee flexed (~95 deg)
        base = {
            0: (0.46, 0.22),
            11: (0.41, 0.32), 12: (0.51, 0.32),
            13: (0.40, 0.43), 14: (0.53, 0.43),
            15: (0.46, 0.50), 16: (0.58, 0.50),
            23: (0.42, 0.56), 24: (0.50, 0.56),
            25: (0.58, 0.58), 26: (0.65, 0.58),
            27: (0.58, 0.82), 28: (0.65, 0.82),
        }
    elif kind == "UPRIGHT":
        # Upright torso, knees occluded (not visible)
        base = {
            0: (0.50, 0.16),
            11: (0.44, 0.28), 12: (0.56, 0.28),
            13: (0.41, 0.40), 14: (0.59, 0.40),
            15: (0.40, 0.52), 16: (0.60, 0.52),
            23: (0.45, 0.55), 24: (0.55, 0.55),
        }
    elif kind == "HORIZONTAL":
        base = {
            0: (0.20, 0.78),
            11: (0.28, 0.76), 12: (0.28, 0.82),
            13: (0.34, 0.72), 14: (0.35, 0.86),
            15: (0.41, 0.73), 16: (0.42, 0.87),
            23: (0.52, 0.77), 24: (0.52, 0.83),
            25: (0.68, 0.78), 26: (0.68, 0.84),
            27: (0.84, 0.79), 28: (0.84, 0.85),
        }
    elif kind == "LEANING / OTHER":
        # ~48 deg forward torso lean with straight-ish knees
        base = {
            0: (0.32, 0.28),
            11: (0.36, 0.35), 12: (0.44, 0.35),
            13: (0.32, 0.46), 14: (0.42, 0.46),
            15: (0.30, 0.56), 16: (0.40, 0.56),
            23: (0.52, 0.53), 24: (0.60, 0.53),
            25: (0.53, 0.72), 26: (0.61, 0.72),
            27: (0.53, 0.90), 28: (0.61, 0.90),
        }
    else:
        raise ValueError(f"Unknown posture kind: {kind}")

    return {k: (min(0.97, max(0.03, x + offset_x)), min(0.97, max(0.03, y + offset_y))) for k, (x, y) in base.items()}


def render_synthetic_frame(coords: dict[int, tuple[float, float]], status, out_path: Path, title: str) -> None:
    """Render an annotated 640x480 synthetic skeleton frame using OpenCV."""
    w, h = 640, 480
    frame = np.full((h, w, 3), 28, dtype=np.uint8)
    # Subtle floor horizon line for visual context
    cv2.line(frame, (0, int(h * 0.88)), (w, int(h * 0.88)), (55, 65, 81), 1, cv2.LINE_AA)

    pts = {idx: (int(x * w), int(y * h)) for idx, (x, y) in coords.items()}
    for a, b in SKELETON_EDGES:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], (0, 220, 0), 2, cv2.LINE_AA)
    for p in pts.values():
        cv2.circle(frame, p, 5, (0, 180, 255), -1, cv2.LINE_AA)

    # Top status panel matching main.py layout
    tilt = "--" if status.tilt is None else f"{status.tilt:.1f} deg"
    speed = "--" if status.speed is None else f"{status.speed:.2f} torso/s"
    lines = [
        f"ScanWell | {title}",
        f"Posture: {status.posture}",
        f"Activity: {status.activity} | {speed}",
        f"Torso tilt: {tilt}",
        f"Alert: {status.alert}",
    ]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 138), (15, 20, 28), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    for i, line in enumerate(lines):
        color = (70, 80, 255) if (i == 4 and status.alert != "NONE") else (245, 245, 245)
        cv2.putText(frame, line, (12, 24 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), frame)


def evaluate_postures() -> dict:
    """Evaluate extract_observation across 5 posture classes (5 jittered samples each)."""
    classes = ["STANDING", "BENT KNEES / SEATED", "UPRIGHT", "HORIZONTAL", "LEANING / OTHER"]
    offsets = [(0.0, 0.0), (-0.04, 0.0), (0.04, 0.0), (0.0, -0.02), (0.02, 0.02)]
    matrix = {c: {p: 0 for p in classes + ["OTHER"]} for c in classes}
    correct = 0
    total = 0

    for label in classes:
        for ox, oy in offsets:
            lm = make_landmarks(posture_template(label, ox, oy))
            obs = extract_observation(lm, 640, 480)
            pred = obs.posture if obs is not None else "OTHER"
            if pred not in matrix[label]:
                pred = "OTHER"
            matrix[label][pred] += 1
            correct += int(pred == label)
            total += 1

    return {"classes": classes, "matrix": matrix, "correct": correct, "total": total, "accuracy": correct / total}


def run_temporal_scenarios(log_path: Path, out_dir: Path) -> dict:
    """Run 8 synthetic temporal sequences (30 Hz) through Monitor and log CSV events."""
    dt = 1.0 / 30.0
    scenarios = []

    def sim_sequence(name: str, expected_fall: bool, steps: list[tuple[float, str, float, float, float]]):
        """steps: list of (duration_s, posture, hip_x, hip_y, tilt_deg) or posture=='NONE'."""
        m = Monitor()
        t = 0.0
        events = 0
        timeline = []
        csv_rows = []
        prev_state = None
        for dur, posture, hx, hy, tilt in steps:
            n_frames = max(1, int(round(dur / dt)))
            for _ in range(n_frames):
                t += dt
                obs = None if posture == "NONE" else Observation(hx, hy, 120.0, tilt, posture)
                st = m.update(obs, t)
                events += int(st.event)
                state = (st.posture, st.activity, st.alert)
                if st.event or state != prev_state:
                    csv_rows.append([
                        name, f"{t:.3f}", "POSSIBLE_FALL" if st.event else "STATE_CHANGE",
                        st.posture, st.activity,
                        "" if st.tilt is None else f"{st.tilt:.2f}",
                        "" if st.speed is None else f"{st.speed:.3f}",
                    ])
                    prev_state = state
                timeline.append({"t": round(t, 3), "hip_y": hy if obs else None, "tilt": tilt if obs else None, "alert": st.alert, "event": st.event})
        detected = events > 0
        scenarios.append({
            "name": name,
            "expected_fall": expected_fall,
            "detected_fall": detected,
            "event_count": events,
            "duration_s": round(t, 2),
            "outcome": (
                "TP" if expected_fall and detected else
                "FP" if (not expected_fall) and detected else
                "FN" if expected_fall and (not detected) else "TN"
            ),
            "timeline": timeline,
            "csv_rows": csv_rows,
        })

    # S1: Rapid Forward Fall & Persistence
    sim_sequence("S1_Rapid_Fall_Persistence", True, [
        (1.0, "STANDING", 320.0, 240.0, 4.0),
        (0.3, "LEANING / OTHER", 325.0, 290.0, 46.0),
        (1.5, "HORIZONTAL", 340.0, 380.0, 84.0),
    ])
    # S2: Rapid Fall followed by Upright Recovery
    sim_sequence("S2_Fall_And_Recovery", True, [
        (1.0, "STANDING", 320.0, 240.0, 3.0),
        (1.2, "HORIZONTAL", 335.0, 385.0, 86.0),
        (1.0, "STANDING", 320.0, 245.0, 5.0),
    ])
    # S3: Slow Controlled Lie-Down (>1.5s fall_window)
    sim_sequence("S3_Slow_Controlled_LieDown", False, [
        (1.0, "STANDING", 320.0, 240.0, 4.0),
        (1.8, "BENT KNEES / SEATED", 320.0, 310.0, 25.0),
        (1.5, "HORIZONTAL", 330.0, 380.0, 85.0),
    ])
    # S4: Normal Standing and Walking
    sim_sequence("S4_Standing_And_Walking", False, [
        (1.5, "STANDING", 240.0, 240.0, 3.0),
        (1.5, "STANDING", 360.0, 240.0, 6.0),
    ])
    # S5: Normal Sitting in Chair
    sim_sequence("S5_Seated_Posture", False, [
        (1.0, "STANDING", 320.0, 240.0, 4.0),
        (2.0, "BENT KNEES / SEATED", 325.0, 295.0, 12.0),
    ])
    # S6: Brief Bend (<0.7s hold)
    sim_sequence("S6_Brief_Bend_Recovery", False, [
        (1.0, "STANDING", 320.0, 240.0, 4.0),
        (0.4, "HORIZONTAL", 325.0, 340.0, 70.0),
        (1.0, "STANDING", 320.0, 240.0, 5.0),
    ])
    # S7: Occlusion / Lost Pose Mid-Candidate
    sim_sequence("S7_Occlusion_Cancels_Candidate", False, [
        (1.0, "STANDING", 320.0, 240.0, 4.0),
        (0.3, "HORIZONTAL", 330.0, 360.0, 82.0),
        (0.3, "NONE", 0.0, 0.0, 0.0),
        (1.2, "HORIZONTAL", 330.0, 360.0, 82.0),
    ])
    # S8: Rapid Intentional Drop to Mat (known geometric false positive)
    sim_sequence("S8_Rapid_Intentional_LieDown", False, [
        (1.0, "STANDING", 320.0, 240.0, 4.0),
        (1.5, "HORIZONTAL", 335.0, 385.0, 86.0),
    ])

    # Write combined CSV event log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "source_elapsed_s", "event", "posture", "activity", "torso_tilt_deg", "hip_speed_torso_per_s"])
        for sc in scenarios:
            w.writerows(sc["csv_rows"])

    tp = sum(1 for s in scenarios if s["outcome"] == "TP")
    fp = sum(1 for s in scenarios if s["outcome"] == "FP")
    fn = sum(1 for s in scenarios if s["outcome"] == "FN")
    tn = sum(1 for s in scenarios if s["outcome"] == "TN")
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    # Render 3 illustrative OpenCV skeleton frames
    m_vis = Monitor()
    st_stand = m_vis.update(extract_observation(make_landmarks(posture_template("STANDING")), 640, 480), 0.1)
    render_synthetic_frame(posture_template("STANDING"), st_stand, out_dir / "frame_standing.png", "Synthetic Standing")

    st_seat = m_vis.update(extract_observation(make_landmarks(posture_template("BENT KNEES / SEATED")), 640, 480), 0.5)
    render_synthetic_frame(posture_template("BENT KNEES / SEATED"), st_seat, out_dir / "frame_seated.png", "Synthetic Seated")

    # Trigger latched fall on visualizer monitor
    horiz_obs = extract_observation(make_landmarks(posture_template("HORIZONTAL")), 640, 480)
    m_vis.update(horiz_obs, 0.9)
    st_fall = m_vis.update(horiz_obs, 1.7)
    render_synthetic_frame(posture_template("HORIZONTAL"), st_fall, out_dir / "frame_fall_alert.png", "Synthetic Possible Fall")

    return {
        "metrics": {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": precision, "recall": recall, "f1": f1},
        "scenarios": [{k: v for k, v in s.items() if k != "csv_rows"} for s in scenarios],
    }


def main() -> None:
    out_dir = ROOT / "benchmark_outputs"
    log_path = ROOT / "logs" / "benchmark_events.csv"
    posture_res = evaluate_postures()
    temporal_res = run_temporal_scenarios(log_path, out_dir)

    summary = {"posture_evaluation": posture_res, "temporal_evaluation": temporal_res}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Posture classification (synthetic): {posture_res['correct']}/{posture_res['total']} ({posture_res['accuracy']:.1%})")
    m = temporal_res["metrics"]
    print(f"Fall detection scenarios (n={len(temporal_res['scenarios'])}): "
          f"TP={m['TP']} FP={m['FP']} FN={m['FN']} TN={m['TN']} | "
          f"Precision={m['precision']:.3f} Recall={m['recall']:.3f} F1={m['f1']:.3f}")
    print(f"CSV log written to: {log_path}")
    print(f"Frames & JSON written to: {out_dir}")


if __name__ == "__main__":
    main()
