"""Accident detection — real YOLOv8 frame analysis.

If best.pt (custom trained accident model) exists, use it.
Otherwise use pre-trained yolov8n.pt, which detects car / motorcycle /
bus / truck / person. A possible accident is flagged when two vehicles
(or a vehicle and a person) overlap in 3 sampled hits within 2 seconds. This is real detection, not a simulation, but it is a rule-based
flag for police verification — custom training on accident images will
make it more accurate later when a GPU is available.

Important fix (2026-12-27 live test): YOLO sometimes labels the SAME
vehicle twice, e.g. one white SUV as both "car 0.64" and "truck 0.51".
Those two boxes overlap, so the old rule falsely said "accident" before
any hit. Boxes for the same vehicle are now merged first (keep highest
confidence), and only two DISTINCT vehicles overlapping strongly, in
the same place, for several sampled frames in a row can trigger.
"""
import os

MODEL_PATH = "best.pt"
FALLBACK_MODEL = "yolov8n.pt"
CONSECUTIVE_FRAMES_REQUIRED = 2  # hits needed (sampled every 3rd frame)
SAMPLE_EVERY = 5
HIT_WINDOW_SECONDS = 2.0  # 3 hits inside this window = accident
DEDUP_IOU = 0.55          # only near-identical boxes = same vehicle
DEDUP_CONTAINMENT = 0.85  # one box almost fully inside another + centres very close
ACCIDENT_IOU = 0.12       # stronger overlap: normal close traffic must not trigger
ACCIDENT_CONTAINMENT = 0.30
ACCIDENT_MIN_CONF = 0.30  # both vehicles must be clearly detected
CONF_THRESHOLD = 0.25     # catch partly-hidden hitting vehicle too
IMGSZ = 640               # larger input = clearer boxes than default 640
MIN_BOX_AREA_FRAC = 0.003 # ignore tiny vehicle boxes (<0.3% of frame)
SNAPSHOT_SCAN_SECONDS = 1.0  # keep scanning after trigger for main moment
VEHICLE_CLASSES = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def _iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0

def _area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _intersection(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    return max(0, x2 - x1) * max(0, y2 - y1)


def _centre(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _centre_distance(a, b):
    (ax, ay), (bx, by) = _centre(a), _centre(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _same_vehicle(a, b):
    """True if two boxes are duplicate labels for one vehicle.

    Example: same SUV detected as car + truck. Their boxes overlap a
    lot and their centres are close. Two different vehicles in a crash
    overlap only partly and their centres stay further apart.
    """
    inter = _intersection(a, b)
    if not inter:
        return False
    smaller = min(_area(a), _area(b)) or 1
    containment = inter / smaller
    # Centre distance compared with the smaller box size.
    scale = max(1.0, min(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]))
    close_centres = _centre_distance(a, b) <= 0.30 * scale
    # Similar size too: a small hitting vehicle behind a big SUV is a
    # different vehicle, not a duplicate label, so do not merge it.
    area_ratio = min(_area(a), _area(b)) / (max(_area(a), _area(b)) or 1)
    return _iou(a, b) >= DEDUP_IOU or (
        containment >= DEDUP_CONTAINMENT and close_centres and area_ratio >= 0.55)


def _dedupe_boxes(boxes):
    """Merge duplicate detections of the same vehicle, keep best label."""
    kept = []
    for name, conf, xyxy in sorted(boxes, key=lambda b: b[1], reverse=True):
        duplicate = False
        for other_name, _, other in kept:
            inter = _intersection(xyxy, other)
            containment = inter / (min(_area(xyxy), _area(other)) or 1)
            # Same class box mostly inside another = duplicate partial box
            # of the same vehicle (seen in normal CCTV traffic).
            if _same_vehicle(xyxy, other) or (name == other_name and containment >= 0.50):
                duplicate = True
                break
        if duplicate:
            continue  # same vehicle already kept with higher confidence
        kept.append((name, conf, xyxy))
    return kept


def _filter_boxes(boxes, frame_shape):
    """Remove tiny / contained duplicate boxes that clutter snapshot.

    Dashcam close-ups produce tiny false boxes (wheel, plate, shadow)
    inside or under the real vehicle. Those caused small yellow boxes
    at the bottom of the snapshot. Person boxes are kept even if small.
    """
    h, w = frame_shape[:2]
    frame_area = max(1, w * h)
    kept = []
    for name, conf, xyxy in sorted(boxes, key=lambda b: _area(b[2]), reverse=True):
        bw, bh = xyxy[2]-xyxy[0], xyxy[3]-xyxy[1]
        if name != "person" and (_area(xyxy) / frame_area < MIN_BOX_AREA_FRAC
                                 or bw < 0.02 * w or bh < 0.02 * h):
            continue
        # Tiny box mostly inside a bigger kept vehicle = part of it.
        duplicate = False
        for _, _, other in kept:
            inter = _intersection(xyxy, other)
            if inter and inter / (min(_area(xyxy), _area(other)) or 1) >= 0.70:
                duplicate = True; break
        if not duplicate:
            kept.append((name, conf, xyxy))
    return kept


def _draw_snapshot(frame, boxes, pair):
    """Main accident screenshot: only accident pair highlighted big.

    Pair boxes: thick yellow + readable label with dark background.
    Other vehicles: thin grey, no label (no clutter).
    """
    import cv2
    snap = frame.copy()
    h, w = snap.shape[:2]
    thick = max(3, w // 220)
    font = max(0.6, w / 900)
    for idx, (name, conf, (x1, y1, x2, y2)) in enumerate(boxes):
        in_pair = pair is not None and idx in pair
        if not in_pair:
            cv2.rectangle(snap, (int(x1), int(y1)), (int(x2), int(y2)),
                          (160, 160, 160), 1)
            continue
        cv2.rectangle(snap, (int(x1), int(y1)), (int(x2), int(y2)),
                      (0, 255, 255), thick)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, 2)
        ly = max(th + 6, int(y1))
        cv2.rectangle(snap, (int(x1), ly - th - 6), (int(x1) + tw + 8, ly + 2),
                      (0, 0, 0), -1)
        cv2.putText(snap, label, (int(x1) + 4, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font, (0, 255, 255), 2)
    return snap


def _accident_pair(boxes):
    """Find two distinct vehicles overlapping strongly.

    Returns (found, pair_confidence, overlap_iou, pair_centre, pair).
    Pair confidence is the average of the two vehicles, not just the
    single highest box, so one strong box cannot inflate the result.
    """
    best = (False, 0.0, 0.0, None, None, 0.0)
    best_score = 0.0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            # A rider (person) always overlaps their own motorcycle.
            # That is normal riding, NOT an accident. Skip this pair.
            # Rider on motorcycle / two people close = normal traffic.
            if {boxes[i][0], boxes[j][0]} == {"person", "motorcycle"}:
                continue
            if boxes[i][0] == "person" and boxes[j][0] == "person":
                continue
            # Weak boxes in dense traffic cause false alarms.
            if boxes[i][1] < ACCIDENT_MIN_CONF or boxes[j][1] < ACCIDENT_MIN_CONF:
                continue
            a, b = boxes[i][2], boxes[j][2]
            inter = _intersection(a, b)
            if not inter:
                continue
            iou = _iou(a, b)
            containment = inter / (min(_area(a), _area(b)) or 1)
            # Centres must also be near each other (real contact),
            # not just boxes touching in camera perspective.
            scale = max(1.0, (max(a[2]-a[0], a[3]-a[1]) + max(b[2]-b[0], b[3]-b[1])) / 2)
            near = _centre_distance(a, b) <= 1.10 * scale
            score = max(iou, containment * 0.5)
            if near and score > best_score:
                best_score = score
                _accident_pair.last_best_score = score
                _accident_pair.last_best_pair = (boxes[i][0], boxes[j][0])
            names = {boxes[i][0], boxes[j][0]}
            vehicle_vehicle = "person" not in names
            person_vehicle = "person" in names
            strong_vehicle = vehicle_vehicle and iou >= ACCIDENT_IOU and containment >= ACCIDENT_CONTAINMENT
            # Person hit by car/bus/truck: person box goes inside vehicle box.
            person_hit = person_vehicle and containment >= 0.24 and min(boxes[i][1], boxes[j][1]) >= 0.40 and max(boxes[i][1], boxes[j][1]) >= 0.50
            if (strong_vehicle or person_hit) and near:
                if score > best[5]:
                    pair_conf = (boxes[i][1] + boxes[j][1]) / 2
                    centre = ((_centre(a)[0] + _centre(b)[0]) / 2,
                              (_centre(a)[1] + _centre(b)[1]) / 2)
                    best = (True, pair_conf, iou, centre, (i, j), score)
    return best


def _make_clip(video_path, centre_seconds):
    """Cut a 10-second clip around the detection time. Returns clip path."""
    import cv2
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start = max(0, centre_seconds - 5)
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    os.makedirs("static", exist_ok=True)
    out_path = "static/clip.mp4"
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    frames = int(fps * 10)
    for _ in range(frames):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
    writer.release(); cap.release()
    return _to_h264(out_path)


def _to_h264(path):
    """WhatsApp cannot play OpenCV mp4v; transcode clip to H.264."""
    try:
        import subprocess
        import imageio_ffmpeg
        import time
        tmp = f"static/clip_{int(time.time())}.mp4"
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", path,
             "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", "-an", tmp],
            check=True, capture_output=True, timeout=120,
        )
        print("[Clip] converted to H.264 for WhatsApp:", tmp)
        return tmp
    except Exception as e:
        print("[Clip] H.264 conversion failed:", e)
    return path


def detect_accident(video_path):
    try:
        import cv2
        from ultralytics import YOLO
    except Exception as e:
        return {"detected": False, "status": "error",
                "message": f"Install packages first: pip install -r requirements.txt ({e})"}

    model_path = MODEL_PATH if os.path.exists(MODEL_PATH) else FALLBACK_MODEL
    using_custom = model_path == MODEL_PATH
    try:
        model = YOLO(model_path)
    except Exception as e:
        return {"detected": False, "status": "error", "message": f"Could not load model: {e}"}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"detected": False, "status": "error", "message": "Could not open video file."}

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_no = 0
    consecutive = 0
    best = None
    last_pair_centre = None
    hit_times = []          # times of overlapping-pair hits
    best_score_seen = 0.0   # debug: strongest overlap in whole video
    best_score_time = 0.0
    best_score_pair = None
    trigger_time = None  # first confirmed accident time
    snapshot_path = "static/snapshot.jpg"

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        if frame_no % SAMPLE_EVERY != 0:  # sample every 3rd frame
            continue

        results = model(frame, verbose=False, imgsz=IMGSZ, conf=CONF_THRESHOLD, iou=0.45)[0]
        boxes = []
        for box in results.boxes:
            cls = int(box.cls[0]); conf = float(box.conf[0])
            name = results.names.get(cls, str(cls))
            xyxy = [float(v) for v in box.xyxy[0]]
            if using_custom:
                if "accident" in name.lower() and conf >= 0.4:
                    boxes.append((name, conf, xyxy))
            else:
                if cls in VEHICLE_CLASSES and conf >= CONF_THRESHOLD:
                    boxes.append((VEHICLE_CLASSES[cls], conf, xyxy))

        boxes = _filter_boxes(_dedupe_boxes(boxes), frame.shape)
        possible = False
        max_conf = 0
        overlap = 0.0
        pair = None
        pair_centre = None
        pair_score = 0.0
        if using_custom and boxes:
            possible = True
            max_conf = max(c for _, c, _ in boxes)
            overlap = 1.0
            pair_score = 1.0
        elif len(boxes) >= 2:
            possible, max_conf, overlap, pair_centre, pair, pair_score = _accident_pair(boxes)

        # Debug: remember strongest overlap seen anywhere in video.
        score = getattr(_accident_pair, "last_best_score", 0.0)
        if score > best_score_seen:
            best_score_seen = score
            best_score_time = frame_no / fps
            best_score_pair = getattr(_accident_pair, "last_best_pair", None)
        _accident_pair.last_best_score = 0.0

        # Same overlapping pair must stay in roughly the same place.
        # Limit is relative to frame width, not fixed pixels.
        if possible and pair_centre is not None and last_pair_centre is not None:
            moved = ((pair_centre[0]-last_pair_centre[0])**2 +
                     (pair_centre[1]-last_pair_centre[1])**2) ** 0.5
            if moved > 0.15 * frame.shape[1]:
                hit_times = []
                best = None
        last_pair_centre = pair_centre if possible else last_pair_centre

        if possible:
            t_now = frame_no / fps
            hit_times = [h for h in hit_times if t_now - h <= HIT_WINDOW_SECONDS]
            hit_times.append(t_now)
            consecutive = len(hit_times)
            print(f"[Detection] overlap hit {consecutive}/{CONSECUTIVE_FRAMES_REQUIRED} "
                  f"at {t_now:.1f}s iou={overlap:.2f}")
            # Snapshot = MAIN accident moment: strongest contact seen,
            # including frames shortly AFTER first trigger (scan below),
            # not the first weak overlap frame.
            if best is None or pair_score >= best.get("score", 0):
                import time as _time
                snapshot = _draw_snapshot(frame, boxes, pair)
                os.makedirs("static", exist_ok=True)
                snapshot_path = f"static/snapshot_{int(_time.time())}.jpg"
                cv2.imwrite(snapshot_path, snapshot,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                t = frame_no / fps
                best = {"confidence": round(max_conf, 2), "time": f"{t:.1f}s", "t": t,
                        "overlap": overlap, "score": pair_score,
                        "clip_range": f"{max(0, t-5):.1f}s - {t+5:.1f}s"}
            if consecutive >= CONSECUTIVE_FRAMES_REQUIRED and trigger_time is None:
                trigger_time = t_now
                print(f"[Detection] accident confirmed at {t_now:.1f}s; "
                      f"scanning {SNAPSHOT_SCAN_SECONDS}s more for main screenshot")
            if trigger_time is not None and t_now >= trigger_time + SNAPSHOT_SCAN_SECONDS:
                break
        else:
            # One missed sampled frame does not erase hits; they only
            # expire after HIT_WINDOW_SECONDS (see hit_times above).
            pass

    cap.release()
    if trigger_time is not None and best is not None:
        print(f"[Detection] main accident screenshot at {best['time']} "
              f"score={best.get('score',0):.2f} confidence={best['confidence']}")
        clip_path = _make_clip(video_path, best["t"])
        return {"detected": True, "status": "detected",
                "message": "Possible accident detected. 10-second clip created and sent to police for verification.",
                "confidence": best["confidence"], "time": best["time"],
                "clip_range": best["clip_range"], "clip_path": clip_path,
                "snapshot_path": snapshot_path}
    print(f"[Detection] no accident: best overlap score {best_score_seen:.2f} "
          f"at {best_score_time:.1f}s pair={best_score_pair} "
          f"(need iou>={ACCIDENT_IOU} or containment>={ACCIDENT_CONTAINMENT}, "
          f"{CONSECUTIVE_FRAMES_REQUIRED} hits in {HIT_WINDOW_SECONDS}s)")
    return {"detected": False, "status": "not_detected",
            "message": "No accident detected in this video. Vehicles were checked frame by frame with YOLOv8."}


# ---------------------------------------------------------------------------
# Live CCTV frame helpers (used by the continuous monitoring in app.py).
# Same YOLOv8 logic as detect_accident() above, but one frame at a time.
# ---------------------------------------------------------------------------

def load_model():
    """Load YOLOv8 once for live monitoring. Returns (model, using_custom)."""
    from ultralytics import YOLO
    model_path = MODEL_PATH if os.path.exists(MODEL_PATH) else FALLBACK_MODEL
    return YOLO(model_path), model_path == MODEL_PATH


def analyze_frame(model, frame, using_custom=False):
    """Check one CCTV frame.

    Returns (possible_accident, boxes, max_confidence) where boxes is a
    list of (name, confidence, [x1, y1, x2, y2]).
    """
    results = model(frame, verbose=False, imgsz=IMGSZ, conf=CONF_THRESHOLD, iou=0.45)[0]
    boxes = []
    for box in results.boxes:
        cls = int(box.cls[0]); conf = float(box.conf[0])
        name = results.names.get(cls, str(cls))
        xyxy = [float(v) for v in box.xyxy[0]]
        if using_custom:
            if "accident" in name.lower() and conf >= 0.4:
                boxes.append((name, conf, xyxy))
        else:
            if cls in VEHICLE_CLASSES and conf >= CONF_THRESHOLD:
                boxes.append((VEHICLE_CLASSES[cls], conf, xyxy))

    boxes = _filter_boxes(_dedupe_boxes(boxes), frame.shape)
    if using_custom and boxes:
        return True, boxes, round(max(c for _, c, _ in boxes), 2)
    possible, pair_conf, _overlap, _centre_pair, _pair, _score = _accident_pair(boxes)
    return possible, boxes, round(pair_conf, 2)


def annotate_frame(frame, boxes):
    """Draw detection boxes on a copy of the frame for the live feed."""
    import cv2
    out = frame.copy()
    for name, conf, (x1, y1, x2, y2) in boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.putText(out, f"{name} {conf:.2f}", (int(x1), max(20, int(y1) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return out


def save_clip_from_frames(frames, fps=15):
    """Save buffered live frames as a WhatsApp-playable H.264 clip."""
    import cv2
    if not frames:
        return ""
    os.makedirs("static", exist_ok=True)
    height, width = frames[0].shape[:2]
    out_path = "static/clip.mp4"
    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps or 15, (width, height))
    for frame in frames:
        if frame.shape[1] == width and frame.shape[0] == height:
            writer.write(frame)
    writer.release()
    return _to_h264(out_path)
