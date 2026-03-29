import os
import cv2
import numpy as np
from datetime import datetime
from ultralytics import YOLO
from insightface.app import FaceAnalysis

from .utils import bbox_to_xywh, normalize_bbox, draw_annotations, nms_boxes

class Stage1Detector:
    def __init__(self,
                 person_model="yolov8x.pt",
                 head_model=None, 
                 device="cuda",
                 tile_size=1024,
                 tile_overlap=0.40, # INCREASED: 40% overlap prevents cutting front-row faces in half
                 iou_thresh_nms=0.55, # INCREASED: Stricter merging so we don't double-count
                 use_tiling=True):
        
        self.device = device
        self.tile_size = int(tile_size)
        self.tile_overlap = float(tile_overlap)
        self.iou_thresh_nms = float(iou_thresh_nms)
        self.use_tiling = bool(use_tiling)

        # Load Models
        self.yolo = YOLO(person_model)
        try: self.yolo.to(device)
        except Exception: pass

        self.head_model = YOLO(head_model) if head_model else None
        if self.head_model:
            try: self.head_model.to(device)
            except Exception: pass

        self.face_model = FaceAnalysis(name="buffalo_l")
        ctx = 0 if self.device.startswith("cuda") else -1
        self.face_model.prepare(ctx_id=ctx, det_size=(640, 640)) # Default internal size for macro

    # ------------------------------
    # ADAPTIVE THRESHOLD (Relaxed)
    # ------------------------------
    def _get_adaptive_thresh(self, y_min, y_max, img_height):
        y_center = (y_min + y_max) / 2.0
        relative_y = y_center / img_height
        
        if relative_y < 0.45:    # Back Row (Tiny)
            return 0.15          
        elif relative_y < 0.75:  # Middle Row
            return 0.25
        else:                    # Front Row (Giant)
            return 0.35          # RELAXED from 0.50 so we don't delete front-row faces

    # ------------------------------
    # TILE GENERATOR
    # ------------------------------
    def _generate_tiles(self, image):
        h, w = image.shape[:2]
        ts = self.tile_size
        ov = max(0.0, min(0.50, self.tile_overlap))
        step = int(ts * (1.0 - ov))
        if step <= 0: step = ts

        tiles = []
        for y in range(0, max(1, h - ts + 1), step):
            for x in range(0, max(1, w - ts + 1), step):
                x2, y2 = min(x + ts, w), min(y + ts, h)
                x1, y1 = max(0, x2 - ts), max(0, y2 - ts)
                tiles.append((x1, y1, x2, y2, image[y1:y2, x1:x2]))
        return tiles

    # ------------------------------
    # MACRO + MICRO DETECTION ENGINES
    # ------------------------------
    def detect_persons(self, image, img_h):
        boxes, scores = [], []
        
        # 1. MACRO PASS (Full Image - Catches Giant Front Row)
        res_macro = self.yolo(image, imgsz=self.tile_size, verbose=False)[0]
        for b in res_macro.boxes:
            if int(b.cls[0]) == 0:
                conf = float(b.conf[0])
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                if conf >= self._get_adaptive_thresh(y1, y2, img_h):
                    boxes.append([x1, y1, x2, y2])
                    scores.append(conf)

        # 2. MICRO PASS (Tiles - Catches Tiny Back Row)
        if self.use_tiling:
            for (ox1, oy1, ox2, oy2, tile) in self._generate_tiles(image):
                res_micro = self.yolo(tile, imgsz=self.tile_size, verbose=False)[0]
                for b in res_micro.boxes:
                    if int(b.cls[0]) == 0:
                        conf = float(b.conf[0])
                        x1, y1, x2, y2 = b.xyxy[0].tolist()
                        gx1, gy1, gx2, gy2 = x1 + ox1, y1 + oy1, x2 + ox1, y2 + oy1
                        if conf >= self._get_adaptive_thresh(gy1, gy2, img_h):
                            boxes.append([gx1, gy1, gx2, gy2])
                            scores.append(conf)

        keep_idx = nms_boxes(boxes, scores, self.iou_thresh_nms)
        return [{"type": "body", "bbox": boxes[i], "score": scores[i]} for i in keep_idx]

    def detect_faces(self, image, img_h):
        boxes, scores, landmarks = [], [], []
        
        # 1. MACRO PASS
        for f in self.face_model.get(image):
            try:
                conf = float(f.det_score) if hasattr(f, "det_score") else 1.0
                x1, y1, x2, y2 = f.bbox.tolist()
                if conf >= self._get_adaptive_thresh(y1, y2, img_h):
                    boxes.append([x1, y1, x2, y2])
                    scores.append(conf)
                    landmarks.append(f.kps.tolist() if hasattr(f, "kps") and f.kps is not None else None)
            except Exception: continue

        # 2. MICRO PASS
        if self.use_tiling:
            for (ox1, oy1, ox2, oy2, tile) in self._generate_tiles(image):
                for f in self.face_model.get(tile):
                    try:
                        conf = float(f.det_score) if hasattr(f, "det_score") else 1.0
                        x1, y1, x2, y2 = f.bbox.tolist()
                        gx1, gy1, gx2, gy2 = x1 + ox1, y1 + oy1, x2 + ox1, y2 + oy1
                        
                        if conf >= self._get_adaptive_thresh(gy1, gy2, img_h):
                            boxes.append([gx1, gy1, gx2, gy2])
                            scores.append(conf)
                            
                            if hasattr(f, "kps") and f.kps is not None:
                                kps = f.kps.copy()
                                kps[:, 0] += ox1
                                kps[:, 1] += oy1
                                landmarks.append(kps.tolist())
                            else: landmarks.append(None)
                    except Exception: continue

        keep_idx = nms_boxes(boxes, scores, self.iou_thresh_nms)
        return [{"type": "face", "bbox": boxes[i], "score": scores[i], "landmarks": landmarks[i]} for i in keep_idx]

    def detect_heads(self, image, img_h):
        if not self.head_model: return []
        boxes, scores = [], []
        
        # MACRO + MICRO combined logic
        passes = [(0, 0, image)]
        if self.use_tiling:
            passes.extend([(t[0], t[1], t[4]) for t in self._generate_tiles(image)])

        for ox1, oy1, tile in passes:
            res = self.head_model(tile, imgsz=self.tile_size, verbose=False)[0]
            for b in res.boxes:
                conf = float(b.conf[0])
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                gx1, gy1, gx2, gy2 = x1 + ox1, y1 + oy1, x2 + ox1, y2 + oy1
                if conf >= self._get_adaptive_thresh(gy1, gy2, img_h):
                    boxes.append([gx1, gy1, gx2, gy2])
                    scores.append(conf)

        keep_idx = nms_boxes(boxes, scores, self.iou_thresh_nms)
        return [{"type": "head", "bbox": boxes[i], "score": scores[i]} for i in keep_idx]

    # ------------------------------
    # MAIN PIPELINE
    # ------------------------------
    def process_image(self, image_path, output_image_dir):
        img = cv2.imread(image_path)
        if img is None: raise ValueError(f"Could not read image: {image_path}")
        H, W = img.shape[:2]
        
        print(f"  -> Extracting Bodies (Macro+Micro)...")
        bodies = self.detect_persons(img, H)
        print(f"  -> Extracting Faces (Macro+Micro)...")
        faces = self.detect_faces(img, H)
        
        heads = []
        if self.head_model:
            print(f"  -> Extracting Heads (Macro+Micro)...")
            heads = self.detect_heads(img, H)

        all_detections = bodies + faces + heads
        final_dets = []
        for i, det in enumerate(all_detections, start=1):
            dbbox = det["bbox"]
            final_dets.append({
                "detection_id": i,
                "type": det["type"],
                "source": "macro_micro_sahi",
                "score": float(det["score"]),
                "bbox": [float(dbbox[0]), float(dbbox[1]), float(dbbox[2]), float(dbbox[3])],
                "bbox_xywh": bbox_to_xywh(dbbox),
                "bbox_norm": normalize_bbox(dbbox, W, H),
                "center": [float((dbbox[0]+dbbox[2]) / 2.0), float((dbbox[1]+dbbox[3]) / 2.0)],
                "area": float(max(0.0, (dbbox[2]-dbbox[0]) * (dbbox[3]-dbbox[1]))),
                "landmarks": det.get("landmarks", None),
            })

        # Save annotated image
        annotated = draw_annotations(img, final_dets)
        annot_name = f"annotated_{os.path.basename(image_path)}"
        os.makedirs(output_image_dir, exist_ok=True)
        cv2.imwrite(os.path.join(output_image_dir, annot_name), annotated)

        return {
            "schema_version": "3.0_MacroMicro",
            "image_filename": os.path.basename(image_path),
            "image_path": image_path,
            "image_width": int(W),
            "image_height": int(H),
            "timestamp": datetime.utcnow().isoformat(),
            "student_count": 0, 
            "detections": final_dets
        }