# paste as: stage2_reasoning/resolver.py
import os
import math
from copy import deepcopy

import cv2
import numpy as np

from .utils import (
    compute_iou,
    bbox_center,
    bbox_area,
    bbox_wh,
    bbox_to_xywh
)


class Stage2Resolver:
    """
    Improved resolver with safer adjacency rules and debug-friendly outputs.
    """

    def __init__(self,
                 face_body_iou=0.30,
                 head_body_iou=0.30,
                 iou_cluster_thresh=0.28,
                 center_dist_factor=0.45,
                 vertical_center_factor=0.9,
                 min_body_area_ratio=0.00018,
                 min_face_area_ratio=0.00004,
                 head_down_aspect_ratio=1.2):
        # thresholds
        self.face_body_iou = face_body_iou
        self.head_body_iou = head_body_iou
        self.iou_cluster_thresh = float(iou_cluster_thresh)
        self.center_dist_factor = float(center_dist_factor)
        self.vertical_center_factor = float(vertical_center_factor)
        self.min_body_area_ratio = float(min_body_area_ratio)
        self.min_face_area_ratio = float(min_face_area_ratio)
        self.head_down_aspect_ratio = float(head_down_aspect_ratio)

    # -------------------------
    # clustering by IoU / proximity (safer)
    # -------------------------
    def _build_adjacency(self, dets, img_w, img_h):
        """
        Build adjacency list between detections with safer rules to prevent long chains:
         - Connect if IoU >= iou_cluster_thresh
         - Or if center distance <= median_height * center_dist_factor AND vertical center diff small
        """
        N = len(dets)
        if N == 0:
            return [[] for _ in range(N)]

        adj = [[] for _ in range(N)]
        centers = [bbox_center(d["bbox"]) for d in dets]
        heights = [max(1.0, d["bbox"][3] - d["bbox"][1]) for d in dets]

        # robust reference height: median of heights (prefer body heights if present)
        body_heights = [h for i, h in enumerate(heights) if dets[i].get("type") == "body"]
        if len(body_heights) >= 3:
            ref_h = float(np.median(body_heights))
        else:
            ref_h = float(np.median(heights)) if heights else 64.0

        # clamp ref_h to reasonable pixel range
        ref_h = max(16.0, min(ref_h, max(img_w, img_h)))

        # thresholds computed from ref_h
        center_threshold = ref_h * self.center_dist_factor
        vert_threshold = ref_h * self.vertical_center_factor

        for i in range(N):
            for j in range(i + 1, N):
                box_i = dets[i]["bbox"]
                box_j = dets[j]["bbox"]

                iou = compute_iou(box_i, box_j)
                if iou >= self.iou_cluster_thresh:
                    adj[i].append(j)
                    adj[j].append(i)
                    continue

                (cx1, cy1) = centers[i]
                (cx2, cy2) = centers[j]
                dist = math.hypot(cx1 - cx2, cy1 - cy2)
                vert_dist = abs(cy1 - cy2)

                # require both close in euclidean sense AND vertically aligned (same row)
                if (dist <= center_threshold) and (vert_dist <= vert_threshold):
                    adj[i].append(j)
                    adj[j].append(i)
                    continue

        return adj

    def _connected_components(self, adj):
        N = len(adj)
        visited = [False] * N
        comps = []
        for i in range(N):
            if visited[i]:
                continue
            stack = [i]
            comp = []
            visited[i] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        stack.append(v)
            comps.append(comp)
        return comps

    # -------------------------
    # decide if cluster is a real student
    # -------------------------
    def _validate_cluster(self, dets, comp_indices, img_w, img_h):
        members = [dets[i] for i in comp_indices]
        types = [m.get("type", "body") for m in members]
        bbox_union = [
            float(min(m["bbox"][0] for m in members)),
            float(min(m["bbox"][1] for m in members)),
            float(max(m["bbox"][2] for m in members)),
            float(max(m["bbox"][3] for m in members)),
        ]
        area_union = bbox_area(bbox_union)
        img_area = float(img_w * img_h) if img_w and img_h else 1.0

        has_body = any(t == "body" for t in types)
        has_face = any(t == "face" for t in types)
        has_head = any(t == "head" for t in types)

        fused_score = max([float(m.get("score", 0.0)) for m in members])

        # reject tiny clusters:
        if area_union / img_area < (self.min_body_area_ratio * 0.25) and not has_face:
            # very small union and no face -> likely noise
            return None

        # reject face-only small faces (poster) unless face is reasonably large
        if has_face and not has_body and not has_head:
            face_mems = [m for m in members if m.get("type") == "face"]
            face_large = False
            for fm in face_mems:
                fa = bbox_area(fm["bbox"])
                if fa / img_area >= self.min_face_area_ratio:
                    face_large = True
            if not face_large:
                # reject as poster/false-positive
                return None

        # must have either body OR head OR sufficiently large face
        if not (has_body or has_head or (has_face and (area_union / img_area) >= self.min_face_area_ratio)):
            return None

        # detect head-down heuristic
        is_head_down = False
        if has_body:
            body_members = [m for m in members if m.get("type") == "body"]
            body_areas = [bbox_area(m["bbox"]) for m in body_members]
            idx_max = int(np.argmax(body_areas))
            body_box = body_members[idx_max]["bbox"]
            bw, bh = bbox_wh(body_box)
            # head-down if extremely wide compared to height or very short absolute height
            median_bh = np.median([bbox_wh(m["bbox"])[1] for m in members]) if members else bh
            if bh > 0 and (bw / (bh + 1e-6)) >= self.head_down_aspect_ratio and bh < (0.6 * median_bh):
                is_head_down = True
            if bh < 28:
                is_head_down = True

        # primary bbox priority: face > head > body
        primary = None
        primary_type = None
        if has_face:
            face_members = [m for m in members if m.get("type") == "face"]
            # choose largest face
            face_areas = [bbox_area(m["bbox"]) for m in face_members]
            idx = int(np.argmax(face_areas))
            primary = face_members[idx]["bbox"]
            primary_type = "face"
        elif has_head:
            head_members = [m for m in members if m.get("type") == "head"]
            head_areas = [bbox_area(m["bbox"]) for m in head_members]
            idx = int(np.argmax(head_areas))
            primary = head_members[idx]["bbox"]
            primary_type = "head"
        elif has_body:
            body_members = [m for m in members if m.get("type") == "body"]
            body_areas = [bbox_area(m["bbox"]) for m in body_members]
            idx = int(np.argmax(body_areas))
            primary = body_members[idx]["bbox"]
            primary_type = "body"

        if primary is None:
            return None

        # final tiny primary filter (accept smaller faces but not microscopic)
        if bbox_area(primary) / img_area < (self.min_face_area_ratio * 0.25) and primary_type == "face":
            return None

        flags = []
        if is_head_down:
            flags.append("head_down")
        if has_face and not has_body:
            flags.append("face_only")
        if has_body and not has_face:
            flags.append("body_only")
        if has_face and has_body:
            flags.append("face+body")

        entity = {
            "members_idx": comp_indices,
            "primary_type": primary_type,
            "bbox": [float(primary[0]), float(primary[1]), float(primary[2]), float(primary[3])],
            "score": float(fused_score),
            "area": float(bbox_area(primary)),
            "flags": flags,
            "valid": True
        }
        return entity

    # -------------------------
    # process one image (record)
    # -------------------------
    def process_record(self, record, debug=False):
        dets = deepcopy(record.get("detections", []))
        W = int(record.get("image_width", 0) or 0)
        H = int(record.get("image_height", 0) or 0)
        if not dets:
            return {
                **record,
                "final_entities": [],
                "student_count": 0
            }

        # ensure floats
        for d in dets:
            d["bbox"] = [float(v) for v in d["bbox"]]

        if debug:
            print(f"[debug] image {record.get('image_filename')} has {len(dets)} detections")
            for i, d in enumerate(dets):
                x1, y1, x2, y2 = d["bbox"]
                cx, cy = bbox_center(d["bbox"])
                a = bbox_area(d["bbox"])
                print(f"  idx={i} type={d.get('type')} score={d.get('score'):.3f} bbox={[int(x1),int(y1),int(x2),int(y2)]} center=({int(cx)},{int(cy)}) area={int(a)}")

        adj = self._build_adjacency(dets, W, H)
        comps = self._connected_components(adj)

        if debug:
            print(f"[debug] connected components (raw) count = {len(comps)}")

        final_entities = []
        for comp in comps:
            ent = self._validate_cluster(dets, comp, W, H)
            if ent is not None:
                final_entities.append(ent)
            else:
                if debug:
                    # print rejection reason micro-inspection
                    members = [dets[i] for i in comp]
                    types = [m.get("type") for m in members]
                    print(f"[debug] rejected comp indices={comp} types={types}")

        # sort and assign IDs
        def sort_key(e):
            x1, y1, x2, y2 = e["bbox"]
            return (float((x1 + x2) / 2.0), float((y1 + y2) / 2.0))
        final_entities.sort(key=sort_key)
        for i, e in enumerate(final_entities, start=1):
            e["person_id"] = int(i)

        return {
            **record,
            "final_entities": final_entities,
            "student_count": len(final_entities)
        }