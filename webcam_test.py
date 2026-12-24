import csv
import math
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from ultralytics import YOLO

WEIGHTS_PATH = "best.pt"
FACE_MODEL_PATH = "face_landmarker.task"
LOG_CSV_PATH = Path("events_log.csv")

CONF_THRESHOLD = 0.45
IOU_THRESHOLD = 0.45
CONFIRM_FRAMES = 3
GRACE_PERIOD = 1.2
MISSING_TIMEOUT = 2.5
GAZE_RAY_LENGTH = 320
GAZE_HIT_PAD = 35          # Pixels of forgiveness around product box for ray intersection
MIN_GAZE_FOR_INTENT = 0.8  # Seconds of gaze to classify as looked before removal

# Canonical 3D face points (mm-ish relative units) for PnP head-pose estimation
MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip (1)
        (0.0, -63.6, -12.5),      # Chin (152)
        (-43.3, 32.7, -26.0),     # Left eye outer corner (33)
        (43.3, 32.7, -26.0),      # Right eye outer corner (263)
        (-28.9, -28.9, -24.1),    # Left mouth corner (61)
        (28.9, -28.9, -24.1),     # Right mouth corner (291)
    ],
    dtype=np.float64,
)
LANDMARK_IDS = [1, 152, 33, 263, 61, 291]


def append_event_csv(row: dict) -> None:
    file_exists = LOG_CSV_PATH.exists()
    fieldnames = [
        "timestamp",
        "track_id",
        "label",
        "outcome",
        "presence_sec",
        "gaze_sec",
        "peak_conf",
        "bbox_xyxy",
    ]
    with LOG_CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def estimate_gaze_ray(face_landmarks, width: int, height: int):
    image_points = np.array(
        [
            (face_landmarks[idx].x * width, face_landmarks[idx].y * height)
            for idx in LANDMARK_IDS
        ],
        dtype=np.float64,
    )

    focal_length = float(width)
    center = (width / 2.0, height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    nose_3d = np.array([(0.0, 0.0, float(GAZE_RAY_LENGTH))], dtype=np.float64)
    nose_2d, _ = cv2.projectPoints(nose_3d, rvec, tvec, camera_matrix, dist_coeffs)

    origin = (int(image_points[0][0]), int(image_points[0][1]))
    tip = (int(nose_2d[0][0][0]), int(nose_2d[0][0][1]))
    return origin, tip


def segment_intersects_expanded_box(p1, p2, bbox, pad: int) -> bool:
    x1, y1, x2, y2 = bbox
    min_x, max_x = x1 - pad, x2 + pad
    min_y, max_y = y1 - pad, y2 + pad

    # Liang-Barsky line clipping against expanded AABB
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    t0, t1 = 0.0, 1.0

    checks = [
        (-dx, p1[0] - min_x),
        (dx, max_x - p1[0]),
        (-dy, p1[1] - min_y),
        (dy, max_y - p1[1]),
    ]
    for p, q in checks:
        if math.isclose(p, 0.0, abs_tol=1e-9):
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def main() -> None:
    if not Path(FACE_MODEL_PATH).exists():
        raise FileNotFoundError(
            f"Missing {FACE_MODEL_PATH}. Download face_landmarker.task into this folder first."
        )

    model = YOLO(WEIGHTS_PATH)

    base_options = mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
    )
    face_landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (VideoCapture(0) failed).")

    tracks = {}
    session_start = time.monotonic()
    last_timestamp_ms = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            now = time.monotonic()
            timestamp_ms = max(last_timestamp_ms + 1, int((now - session_start) * 1000))
            last_timestamp_ms = timestamp_ms

            # 1) Gaze ray from MediaPipe FaceLandmarker
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            face_res = face_landmarker.detect_for_video(mp_image, timestamp_ms)

            gaze_ray = None
            if face_res.face_landmarks:
                gaze_ray = estimate_gaze_ray(face_res.face_landmarks[0], w, h)

            # 2) Product tracking from YOLO26n
            results = model.track(
                frame,
                conf=CONF_THRESHOLD,
                iou=IOU_THRESHOLD,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
            )

            annotated = frame.copy()
            r = results[0]
            seen_ids = set()
            active_boxes = []

            if r.boxes is not None and len(r.boxes) > 0:
                boxes = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                clss = r.boxes.cls.cpu().numpy().astype(int)
                ids = (
                    r.boxes.id.cpu().numpy().astype(int)
                    if r.boxes.id is not None
                    else [-1] * len(boxes)
                )

                for box, conf, cls_id, track_id in zip(boxes, confs, clss, ids):
                    if track_id == -1:
                        continue
                    x1, y1, x2, y2 = map(int, box)
                    label = model.names.get(cls_id, str(cls_id))
                    active_boxes.append((track_id, label, float(conf), (x1, y1, x2, y2)))

            # Draw gaze ray first so we know which boxes are being looked at
            looked_ids = set()
            if gaze_ray is not None:
                origin, tip = gaze_ray
                for track_id, _, _, bbox in active_boxes:
                    if segment_intersects_expanded_box(origin, tip, bbox, GAZE_HIT_PAD):
                        looked_ids.add(track_id)

                ray_color = (0, 255, 255) if looked_ids else (255, 180, 60)
                cv2.line(annotated, origin, tip, ray_color, 3)
                cv2.circle(annotated, origin, 5, (0, 255, 0), -1)
                cv2.circle(annotated, tip, 6, ray_color, -1)

            # Update tracks (presence + gaze dwell)
            for track_id, label, conf, bbox in active_boxes:
                x1, y1, x2, y2 = bbox
                seen_ids.add(track_id)
                is_looked = track_id in looked_ids

                if track_id not in tracks:
                    tracks[track_id] = {
                        "label": label,
                        "hits": 1,
                        "confirmed": False,
                        "last_seen": now,
                        "last_tick": now,
                        "missing_since": None,
                        "presence_sec": 0.0,
                        "gaze_sec": 0.0,
                        "peak_conf": conf,
                        "last_bbox": bbox,
                        "status": "CANDIDATE",
                        "logged_exit": False,
                    }
                else:
                    t = tracks[track_id]
                    if t["status"] == "REMOVED":
                        t["hits"] = 1
                        t["confirmed"] = False
                        t["presence_sec"] = 0.0
                        t["gaze_sec"] = 0.0
                        t["peak_conf"] = conf
                        t["status"] = "CANDIDATE"
                        t["logged_exit"] = False
                    else:
                        t["hits"] += 1
                        dt = now - t["last_tick"]
                        if t["confirmed"] and (now - t["last_seen"]) <= GRACE_PERIOD:
                            t["presence_sec"] += dt
                            if is_looked:
                                t["gaze_sec"] += dt
                        t["peak_conf"] = max(t["peak_conf"], conf)

                    t["last_seen"] = now
                    t["last_tick"] = now
                    t["missing_since"] = None
                    t["last_bbox"] = bbox

                    if t["hits"] >= CONFIRM_FRAMES:
                        t["confirmed"] = True
                        t["status"] = "GAZING" if is_looked else "VISIBLE"

                t = tracks[track_id]
                color = (0, 255, 255) if is_looked else ((0, 220, 120) if t["confirmed"] else (0, 200, 255))
                tag = (
                    f"#{track_id} {label} | gaze:{t['gaze_sec']:.1f}s / pres:{t['presence_sec']:.1f}s"
                    if t["confirmed"]
                    else f"#{track_id} checking ({t['hits']}/{CONFIRM_FRAMES})"
                )
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated,
                    tag,
                    (x1, max(22, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    color,
                    2,
                )

            # Check missing/removed items and log outcome
            for track_id, t in tracks.items():
                if track_id in seen_ids or t["status"] == "REMOVED":
                    continue

                if t["missing_since"] is None:
                    t["missing_since"] = now

                absent_for = now - t["missing_since"]
                if not t["confirmed"]:
                    if absent_for >= GRACE_PERIOD:
                        t["status"] = "REMOVED"
                        t["logged_exit"] = True
                else:
                    if absent_for < GRACE_PERIOD:
                        t["status"] = "FLICKER_GRACE"
                    elif absent_for < MISSING_TIMEOUT:
                        t["status"] = "MISSING"
                    else:
                        t["status"] = "REMOVED"
                        if not t["logged_exit"]:
                            t["logged_exit"] = True
                            outcome = (
                                "LOOKED_AND_REMOVED"
                                if t["gaze_sec"] >= MIN_GAZE_FOR_INTENT
                                else "UNATTENDED_REMOVAL"
                            )
                            elapsed = round(now - session_start, 2)
                            print(
                                f"[EVENT] #{track_id} ({t['label']}) -> {outcome} "
                                f"| gaze={t['gaze_sec']:.2f}s | presence={t['presence_sec']:.2f}s"
                            )
                            append_event_csv(
                                {
                                    "timestamp": elapsed,
                                    "track_id": track_id,
                                    "label": t["label"],
                                    "outcome": outcome,
                                    "presence_sec": round(t["presence_sec"], 2),
                                    "gaze_sec": round(t["gaze_sec"], 2),
                                    "peak_conf": round(t["peak_conf"], 3),
                                    "bbox_xyxy": str(t["last_bbox"]),
                                }
                            )

            # Compact HUD
            y = 28
            for track_id, t in list(tracks.items())[-5:]:
                if t["status"] == "CANDIDATE":
                    continue
                line = f"#{track_id} {t['status']} | gaze {t['gaze_sec']:.1f}s"
                cv2.putText(annotated, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 220, 90), 2)
                y += 24

            cv2.imshow("Retail Gaze + Shelf Tracker", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        face_landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
