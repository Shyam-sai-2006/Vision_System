# stage2_reasoning/diagnose.py
import os
import json
import math
import csv
from collections import Counter, defaultdict

import cv2
import numpy as np

from .utils import convert_numpy, bbox_center, bbox_area

# ---------- helper viz funcs ----------
def draw_raw_detections(img, dets, out_path):
    im = img.copy()
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = map(int, map(round, d["bbox"]))
        typ = d.get("type", "obj")
        score = d.get("score", 0.0)
        label = f"{i}:{typ}:{score:.2f}"
        color = (0,255,0) if typ=="body" else ((255,0,0) if typ=="face" else (0,165,255))
        cv2.rectangle(im, (x1,y1),(x2,y2), color, 1)
        cv2.putText(im, label, (x1, max(0,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    cv2.imwrite(out_path, im)

def draw_clusters(img, dets, comps, out_path):
    im = img.copy()
    # random color for each component
    colors = [tuple(map(int, np.random.randint(0,255,3).tolist())) for _ in range(len(comps)+1)]
    for ci, comp in enumerate(comps):
        color = colors[ci % len(colors)]
        for idx in comp:
            d = dets[idx]
            x1,y1,x2,y2 = map(int, map(round, d["bbox"]))
            cv2.rectangle(im, (x1,y1),(x2,y2), color, 2)
            cv2.putText(im, f"{ci}:{idx}", (x1, max(0,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        # optionally draw convex hull of centers
        centers = [tuple(map(int, map(round, bbox_center(dets[idx]["bbox"])))) for idx in comp]
        if len(centers) >= 3:
            pts = np.array(centers, np.int32).reshape((-1,1,2))
            cv2.polylines(im, [pts], True, color, 1)
    cv2.imwrite(out_path, im)

def draw_edges(img, dets, adj, out_path):
    im = img.copy()
    for i, nbrs in enumerate(adj):
        c1 = tuple(map(int, map(round, bbox_center(dets[i]["bbox"]))))
        for j in nbrs:
            c2 = tuple(map(int, map(round, bbox_center(dets[j]["bbox"]))))
            cv2.line(im, c1, c2, (200,200,0), 1)
    cv2.imwrite(out_path, im)

def heatmap_centers(img, dets, out_path):
    H, W = img.shape[:2]
    heat = np.zeros((H,W), dtype=np.float32)
    for d in dets:
        cx, cy = map(int, map(round, bbox_center(d["bbox"])))
        cv2.circle(heat, (cx, cy), 10, 1.0, -1)
    heat = cv2.GaussianBlur(heat, (51,51), 0)
    heat_norm = np.uint8(255 * (heat / (heat.max() if heat.max()>0 else 1.0)))
    heat_color = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.6, heat_color, 0.4, 0)
    cv2.imwrite(out_path, overlay)

# ---------- simple adjacency reimplementation (same as in resolver) ----------
def compute_iou(a,b):
    xA = max(a[0], b[0]); yA = max(a[1], b[1]); xB = min(a[2], b[2]); yB = min(a[3], b[3])
    inter = max(0, xB-xA) * max(0, yB-yA)
    aarea = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    barea = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = aarea + barea - inter
    return 0.0 if union<=0 else inter/union

def build_adjacency(dets, img_w, img_h, iou_thresh=0.28, center_factor=0.45, vert_factor=0.9):
    N = len(dets)
    adj = [[] for _ in range(N)]
    centers = [bbox_center(d["bbox"]) for d in dets]
    heights = [max(1.0, d["bbox"][3]-d["bbox"][1]) for d in dets]
    body_heights = [h for i,h in enumerate(heights) if dets[i].get("type")=="body"]
    ref_h = float(np.median(body_heights)) if len(body_heights)>=3 else float(np.median(heights)) if heights else 64.0
    ref_h = max(16.0, min(ref_h, max(img_w, img_h)))
    ct = ref_h * center_factor
    vt = ref_h * vert_factor
    for i in range(N):
        for j in range(i+1,N):
            iou = compute_iou(dets[i]["bbox"], dets[j]["bbox"])
            if iou >= iou_thresh:
                adj[i].append(j); adj[j].append(i); continue
            (cx1,cy1) = centers[i]; (cx2,cy2) = centers[j]
            dist = math.hypot(cx1-cx2, cy1-cy2); vert = abs(cy1-cy2)
            if dist <= ct and vert <= vt:
                adj[i].append(j); adj[j].append(i)
    return adj

def connected_components(adj):
    N = len(adj); visited=[False]*N; comps=[]
    for i in range(N):
        if visited[i]: continue
        stack=[i]; comp=[]
        visited[i]=True
        while stack:
            u=stack.pop(); comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v]=True; stack.append(v)
        comps.append(comp)
    return comps

# ---------- main diagnostic runner ----------
def run_diagnostics(stage1_output_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    dedup_path = os.path.join(stage1_output_dir, "detections_dedup.json")
    raw_path = os.path.join(stage1_output_dir, "detections.json")
    path = dedup_path if os.path.exists(dedup_path) else raw_path if os.path.exists(raw_path) else None
    if path is None:
        raise FileNotFoundError("No stage1 output json found in " + stage1_output_dir)
    with open(path, "r") as f:
        records = json.load(f)

    summary_rows = []
    for rec in records:
        fname = rec["image_filename"]
        ipath = rec["image_path"]
        print(f"\n[diag] image: {fname}")
        dets = rec.get("detections", [])
        print(f" raw detections count: {len(dets)}")
        cnt = Counter([d.get("type","unknown") for d in dets])
        print(" counts by type:", dict(cnt))
        # print sample detections
        for i,d in enumerate(dets):
            bbox = [int(round(x)) for x in d["bbox"]]
            cx,cy = map(int,map(round,bbox_center(d["bbox"])))
            area = int(bbox_area(d["bbox"]))
            print(f"  idx={i} id={d.get('detection_id')} type={d.get('type')} score={d.get('score'):.3f} bbox={bbox} center=({cx},{cy}) area={area}")

        # adjacency and comps
        img = cv2.imread(ipath)
        H,W = img.shape[:2] if img is not None else (rec.get("image_height"), rec.get("image_width"))
        adj = build_adjacency(dets, W, H)
        comps = connected_components(adj)
        comp_sizes = sorted([len(c) for c in comps], reverse=True)
        print(f" connected components: {len(comps)} sizes (desc): {comp_sizes[:10]}")
        # produce visuals
        raw_out = os.path.join(out_dir, f"raw_{fname}")
        draw_raw_detections(img, dets, raw_out)
        print(" wrote:", raw_out)
        cluster_out = os.path.join(out_dir, f"clusters_{fname}")
        draw_clusters(img, dets, comps, cluster_out)
        print(" wrote:", cluster_out)
        edge_out = os.path.join(out_dir, f"edges_{fname}")
        draw_edges(img, dets, adj, edge_out)
        print(" wrote:", edge_out)
        heat_out = os.path.join(out_dir, f"heat_{fname}")
        heatmap_centers(img, dets, heat_out)
        print(" wrote:", heat_out)

        # write CSV cluster membership file
        csvfile = os.path.join(out_dir, f"cluster_members_{fname}.csv")
        rows=[]
        for ci,comp in enumerate(comps):
            for idx in comp:
                d=dets[idx]
                rows.append({
                    "image_filename": fname,
                    "cluster_id": ci,
                    "det_idx": idx,
                    "detection_id": d.get("detection_id"),
                    "type": d.get("type"),
                    "score": float(d.get("score",0.0)),
                    "x1": float(d["bbox"][0]),
                    "y1": float(d["bbox"][1]),
                    "x2": float(d["bbox"][2]),
                    "y2": float(d["bbox"][3])
                })
        keys = ["image_filename","cluster_id","det_idx","detection_id","type","score","x1","y1","x2","y2"]
        with open(csvfile,"w",newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        print(" wrote cluster CSV:", csvfile)

        summary_rows.append({
            "image_filename": fname,
            "raw_detections": len(dets),
            "num_clusters": len(comps),
            "largest_cluster_size": max([len(c) for c in comps]) if comps else 0,
            "median_cluster_size": int(np.median([len(c) for c in comps])) if comps else 0
        })

    # summary CSV
    sum_csv = os.path.join(out_dir, "diagnostic_summary.csv")
    keys = ["image_filename","raw_detections","num_clusters","largest_cluster_size","median_cluster_size"]
    with open(sum_csv,"w",newline="") as sf:
        writer = csv.DictWriter(sf, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summary_rows)
    print("\n[diag] wrote summary:", sum_csv)
    print("[diag] Completed diagnostics. Inspect images and cluster CSVs in", out_dir)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1_output_dir", default="output/stage1_output")
    parser.add_argument("--out_dir", default="output/stage2_output/diagnostics")
    args = parser.parse_args()
    run_diagnostics(args.stage1_output_dir, args.out_dir)