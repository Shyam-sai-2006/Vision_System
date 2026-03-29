import os
import json
import argparse
from copy import deepcopy
from datetime import datetime

import cv2
import numpy as np

# reuse utilities from stage1
from .utils import (
    compute_iou,
    draw_annotations,
    convert_numpy
)


def greedy_match_pairs(pools_a, pools_b, dets, iou_threshold):
    """
    Greedy matching between two pools of detection indices (A vs B).
    Returns list of (a_idx, b_idx) matched pairs.
    Algorithm:
      - compute all pairs with IoU >= threshold
      - sort by IoU desc
      - greedily take pairs where both indices are unmatched
    """
    pairs = []
    candidates = []
    for a in pools_a:
        for b in pools_b:
            iou = compute_iou(dets[a]["bbox"], dets[b]["bbox"])
            if iou >= iou_threshold:
                candidates.append((iou, a, b))
    # sort descending IoU
    candidates.sort(key=lambda x: x[0], reverse=True)

    used_a = set()
    used_b = set()
    for iou, a, b in candidates:
        if a in used_a or b in used_b:
            continue
        used_a.add(a)
        used_b.add(b)
        pairs.append((a, b, float(iou)))
    return pairs


def build_person_groups(dets, face_body_iou=0.3, head_body_iou=0.3):
    """
    Input:
      - dets: list of detection dicts (each with keys: detection_id, type, bbox, score, ...)
    Returns:
      - groups: list of dicts:
          {
            "person_id": int,
            "member_detection_ids": [original detection ids],
            "primary_type": "face"/"head"/"body",
            "bbox": [x1,y1,x2,y2],
            "score": float,
            "members": [list of member det dicts],
          }
    """
    # map index -> det
    # Use index positions (0..N-1) for matching
    N = len(dets)
    indices = list(range(N))
    face_idxs = [i for i in indices if dets[i]["type"] == "face"]
    head_idxs = [i for i in indices if dets[i]["type"] == "head"]
    body_idxs = [i for i in indices if dets[i]["type"] == "body"]

    matched_face = set()
    matched_head = set()
    matched_body = set()

    groups = []

    # 1) Match faces <-> bodies
    fb_pairs = greedy_match_pairs(face_idxs, body_idxs, dets, face_body_iou)
    for a_idx, b_idx, iou in fb_pairs:
        matched_face.add(a_idx)
        matched_body.add(b_idx)
        members = [dets[a_idx], dets[b_idx]]
        # primary is face (per your requirement)
        primary_bbox = dets[a_idx]["bbox"]
        primary_type = "face"
        primary_score = float(max(dets[a_idx].get("score", 0.0), dets[b_idx].get("score", 0.0)))
        groups.append({
            "members_idx": [a_idx, b_idx],
            "member_detection_ids": [dets[a_idx]["detection_id"], dets[b_idx]["detection_id"]],
            "primary_type": primary_type,
            "bbox": [float(x) for x in primary_bbox],
            "score": float(primary_score),
            "members": members,
            "iou_face_body": float(iou)
        })

    # 2) Match remaining heads <-> bodies (only bodies not already matched)
    remaining_body_idxs = [i for i in body_idxs if i not in matched_body]
    remaining_head_idxs = [i for i in head_idxs if i not in matched_head]
    hb_pairs = greedy_match_pairs(remaining_head_idxs, remaining_body_idxs, dets, head_body_iou)
    for a_idx, b_idx, iou in hb_pairs:
        matched_head.add(a_idx)
        matched_body.add(b_idx)
        members = [dets[a_idx], dets[b_idx]]
        primary_bbox = dets[a_idx]["bbox"]
        primary_type = "head"
        primary_score = float(max(dets[a_idx].get("score", 0.0), dets[b_idx].get("score", 0.0)))
        groups.append({
            "members_idx": [a_idx, b_idx],
            "member_detection_ids": [dets[a_idx]["detection_id"], dets[b_idx]["detection_id"]],
            "primary_type": primary_type,
            "bbox": [float(x) for x in primary_bbox],
            "score": float(primary_score),
            "members": members,
            "iou_head_body": float(iou)
        })

    # 3) Remaining faces not matched -> standalone persons
    for fi in face_idxs:
        if fi in matched_face:
            continue
        members = [dets[fi]]
        groups.append({
            "members_idx": [fi],
            "member_detection_ids": [dets[fi]["detection_id"]],
            "primary_type": "face",
            "bbox": [float(x) for x in dets[fi]["bbox"]],
            "score": float(dets[fi].get("score", 0.0)),
            "members": members
        })

    # 4) Remaining heads not matched -> standalone persons
    for hi in head_idxs:
        if hi in matched_head:
            continue
        members = [dets[hi]]
        groups.append({
            "members_idx": [hi],
            "member_detection_ids": [dets[hi]["detection_id"]],
            "primary_type": "head",
            "bbox": [float(x) for x in dets[hi]["bbox"]],
            "score": float(dets[hi].get("score", 0.0)),
            "members": members
        })

    # 5) Remaining bodies not matched -> standalone persons
    for bi in body_idxs:
        if bi in matched_body:
            continue
        members = [dets[bi]]
        groups.append({
            "members_idx": [bi],
            "member_detection_ids": [dets[bi]["detection_id"]],
            "primary_type": "body",
            "bbox": [float(x) for x in dets[bi]["bbox"]],
            "score": float(dets[bi].get("score", 0.0)),
            "members": members
        })

    # stable order: sort groups left-to-right then top-to-bottom by bbox center (optional)
    def bbox_center_key(g):
        x1, y1, x2, y2 = g["bbox"]
        return (float((x1 + x2) / 2.0), float((y1 + y2) / 2.0))

    groups.sort(key=bbox_center_key)
    # assign sequential person_id starting from 1
    for idx, g in enumerate(groups, start=1):
        g["person_id"] = int(idx)

    return groups


def dedupe_all_records(input_json_path, out_dir,
                       face_body_iou=0.30, head_body_iou=0.30,
                       save_annotated=True):
    """
    input_json_path: path to detections.json emitted by stage1
    out_dir: output/stage1_output (where we'll save dedup outputs)
    """

    with open(input_json_path, "r") as f:
        records = json.load(f)

    dedup_records = []
    total_count = 0

    annotated_out_dir = os.path.join(out_dir, "annotated_images_dedup")
    if save_annotated:
        os.makedirs(annotated_out_dir, exist_ok=True)

    for rec in records:
        image_filename = rec["image_filename"]
        image_path = rec["image_path"]
        H = int(rec.get("image_height", 0))
        W = int(rec.get("image_width", 0))

        dets = rec.get("detections", [])
        if not dets:
            # no detections
            dedup_records.append({
                **rec,
                "student_count": 0,
                "dedup_timestamp": datetime.utcnow().isoformat(),
                "dedup_detections": []
            })
            continue

        groups = build_person_groups(dets, face_body_iou=face_body_iou, head_body_iou=head_body_iou)

        # Build dedup_detections in the same schema structure
        dedup_dets = []
        for g in groups:
            det_entry = {
                "person_id": int(g["person_id"]),
                "member_detection_ids": list(g["member_detection_ids"]),
                "type": g["primary_type"],
                "source": "postprocess_dedup",
                "score": float(g.get("score", 0.0)),
                "bbox": [float(x) for x in g["bbox"]],
                "bbox_xywh": [float(x) for x in [g["bbox"][0], g["bbox"][1], g["bbox"][2] - g["bbox"][0], g["bbox"][3] - g["bbox"][1]]],
                "bbox_norm": [
                    float(g["bbox"][0]) / float(W) if W else None,
                    float(g["bbox"][1]) / float(H) if H else None,
                    float(g["bbox"][2]) / float(W) if W else None,
                    float(g["bbox"][3]) / float(H) if H else None,
                ],
                "center": [
                    float((g["bbox"][0] + g["bbox"][2]) / 2.0),
                    float((g["bbox"][1] + g["bbox"][3]) / 2.0)
                ],
                "area": float((g["bbox"][2] - g["bbox"][0]) * (g["bbox"][3] - g["bbox"][1])),
                "members": g["members"],
                "notes": None
            }
            dedup_dets.append(det_entry)

        # Save annotated image (only primary boxes)
        if save_annotated:
            try:
                img = cv2.imread(image_path)
                if img is not None:
                    # transform dedup_dets to drawing-friendly format
                    draw_list = []
                    for d in dedup_dets:
                        draw_list.append({
                            "detection_id": d["person_id"],
                            "type": d["type"],
                            "score": d["score"],
                            "bbox": d["bbox"]
                        })
                    annotated_img = draw_annotations(img, draw_list)
                    annotated_name = f"annotated_dedup_{image_filename}"
                    cv2.imwrite(os.path.join(annotated_out_dir, annotated_name), annotated_img)
                else:
                    print(f"[postprocess] warning: could not read image {image_path} for annotation")
            except Exception as e:
                print(f"[postprocess] warning: failed writing annotated for {image_filename}: {e}")

        dedup_record = {
            "schema_version": rec.get("schema_version", "1.1") + "_dedup",
            "image_filename": image_filename,
            "image_path": image_path,
            "annotated_filename": f"annotated_dedup_{image_filename}" if save_annotated else None,
            "image_width": W,
            "image_height": H,
            "timestamp": rec.get("timestamp", None),
            "dedup_timestamp": datetime.utcnow().isoformat(),
            "student_count": len(dedup_dets),
            "detections": dedup_dets
        }
        total_count += len(dedup_dets)
        dedup_records.append(dedup_record)

        print(f"[postprocess] {image_filename} => dedup students = {len(dedup_dets)}")

    # write outputs
    # JSON
    out_json = os.path.join(out_dir, "detections_dedup.json")
    with open(out_json, "w") as f:
        json.dump(dedup_records, f, indent=2, default=convert_numpy)

    # NDJSON
    out_ndjson = os.path.join(out_dir, "detections_dedup.ndjson")
    with open(out_ndjson, "w") as f:
        for r in dedup_records:
            f.write(json.dumps(r, default=convert_numpy) + "\n")

    # CSV (flattened)
    out_csv = os.path.join(out_dir, "detections_dedup.csv")
    import csv as _csv
    rows = []
    for r in dedup_records:
        for d in r["detections"]:
            rows.append({
                "image_filename": r["image_filename"],
                "person_id": d["person_id"],
                "member_detection_ids": "|".join(map(str, d["member_detection_ids"])),
                "type": d["type"],
                "score": float(d["score"]),
                "x1": float(d["bbox"][0]),
                "y1": float(d["bbox"][1]),
                "x2": float(d["bbox"][2]),
                "y2": float(d["bbox"][3])
            })
    if rows:
        keys = list(rows[0].keys())
        with open(out_csv, "w", newline="") as f:
            writer = _csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

    print(f"[postprocess] total dedup students across images = {total_count}")
    print(f"[postprocess] wrote: {out_json}, {out_ndjson}, {out_csv}")
    if save_annotated:
        print(f"[postprocess] wrote annotated images to {annotated_out_dir}")

    return dedup_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage1 postprocess deduplicate face/body detections into person-level counts.")
    parser.add_argument("--stage1_output_dir", type=str, default="output/stage1_output", help="Stage1 output directory containing detections.json")
    parser.add_argument("--face_body_iou", type=float, default=0.30, help="IoU threshold to match face<->body")
    parser.add_argument("--head_body_iou", type=float, default=0.30, help="IoU threshold to match head<->body")
    parser.add_argument("--no_annot", action="store_true", help="Do not write dedup annotated images")
    args = parser.parse_args()

    detections_json = os.path.join(args.stage1_output_dir, "detections.json")
    if not os.path.exists(detections_json):
        raise FileNotFoundError(f"{detections_json} not found. Run stage1 first.")

    dedup_records = dedupe_all_records(
        detections_json,
        args.stage1_output_dir,
        face_body_iou=args.face_body_iou,
        head_body_iou=args.head_body_iou,
        save_annotated=(not args.no_annot)
    )