import os
import json
import csv
import cv2
import numpy as np

# -------------------------------
# NUMPY SAFE JSON SERIALIZER
# -------------------------------
def convert_numpy(obj):
    import numpy as _np
    if isinstance(obj, _np.integer):
        return int(obj)
    if isinstance(obj, _np.floating):
        return float(obj)
    if isinstance(obj, _np.ndarray):
        return obj.tolist()
    return obj

# -------------------------------
# IOU
# -------------------------------
def compute_iou(boxA, boxB):
    xA = max(float(boxA[0]), float(boxB[0]))
    yA = max(float(boxA[1]), float(boxB[1]))
    xB = min(float(boxA[2]), float(boxB[2]))
    yB = min(float(boxA[3]), float(boxB[3]))

    interW = max(0.0, xB - xA)
    interH = max(0.0, yB - yA)
    interArea = interW * interH

    boxAArea = max(0.0, (float(boxA[2]) - float(boxA[0]))) * max(0.0, (float(boxA[3]) - float(boxA[1])))
    boxBArea = max(0.0, (float(boxB[2]) - float(boxB[0]))) * max(0.0, (float(boxB[3]) - float(boxB[1])))

    union = boxAArea + boxBArea - interArea
    if union <= 0:
        return 0.0
    return float(interArea / union)

# -------------------------------
# BBOX UTILITIES
# -------------------------------
def bbox_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def bbox_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))

def bbox_wh(box):
    x1, y1, x2, y2 = box
    return (max(0.0, x2 - x1), max(0.0, y2 - y1))

def bbox_to_xywh(box):
    x1, y1, x2, y2 = box
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]

# -------------------------------
# DRAW ANNOTATIONS (CLEAN)
# -------------------------------
def draw_final_annotations(image, final_entities):
    """
    final_entities: list of dicts with keys:
      person_id, primary_type, bbox, score, flags (optional)
    """
    im = image.copy()
    for ent in final_entities:
        pid = ent["person_id"]
        bbox = ent["bbox"]
        typ = ent.get("primary_type", "person")
        score = ent.get("score", 0.0)
        x1, y1, x2, y2 = map(int, map(round, bbox))

        # color: face=blue, head=orange, body=green; invalid=red overlay
        if typ == "face":
            color = (200, 100, 0)  # bluish
        elif typ == "head":
            color = (0, 165, 255)  # orange
        else:
            color = (0, 200, 0)    # green

        cv2.rectangle(im, (x1, y1), (x2, y2), color, 2)
        label = f"#{pid} {typ} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(im, (x1, max(0, y1 - th - 6)), (x1 + tw, y1), color, -1)
        cv2.putText(im, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

        # flags overlay
        flags = ent.get("flags", [])
        if flags:
            flag_text = ",".join(flags)
            (ftw, fth), _ = cv2.getTextSize(flag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            cv2.rectangle(im, (x1, y2), (x1 + ftw, y2 + fth + 6), (0,0,0), -1)
            cv2.putText(im, flag_text, (x1, y2 + fth + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1, cv2.LINE_AA)

    return im

# -------------------------------
# SAVE OUTPUTS
# -------------------------------
def save_stage2_outputs(records, output_dir, prefix="stage2"):
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, f"{prefix}_detections.json")
    ndjson_path = os.path.join(output_dir, f"{prefix}_detections.ndjson")
    csv_path = os.path.join(output_dir, f"{prefix}_detections.csv")

    # JSON
    with open(json_path, "w") as f:
        json.dump(records, f, indent=2, default=convert_numpy)

    # NDJSON
    with open(ndjson_path, "w") as f:
        for r in records:
            f.write(json.dumps(r, default=convert_numpy) + "\n")

    # CSV flattened
    rows = []
    for r in records:
        for ent in r.get("final_entities", []):
            rows.append({
                "image_filename": r["image_filename"],
                "person_id": ent["person_id"],
                "type": ent.get("primary_type", ""),
                "score": float(ent.get("score", 0.0)),
                "flags": "|".join(ent.get("flags", [])),
                "x1": float(ent["bbox"][0]),
                "y1": float(ent["bbox"][1]),
                "x2": float(ent["bbox"][2]),
                "y2": float(ent["bbox"][3])
            })

    if rows:
        keys = list(rows[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

    return json_path, ndjson_path, csv_path