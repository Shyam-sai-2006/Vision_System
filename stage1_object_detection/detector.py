# detector.py
import os
import cv2
from datetime import datetime

from .utils import bbox_to_xywh, normalize_bbox, draw_annotations, nms_boxes
from .engine_utils import generate_tiles, get_adaptive_thresh
from .experts import ExpertCommittee

class Stage1Detector:
    def __init__(self,
                 person_model="yolov8x.pt",
                 head_model=None, 
                 device="cuda",
                 tile_size=1024,
                 tile_overlap=0.40, 
                 iou_thresh_nms=0.55, 
                 use_tiling=True):
        
        self.device = device
        self.tile_size = int(tile_size)
        self.tile_overlap = float(tile_overlap)
        self.iou_thresh_nms = float(iou_thresh_nms)
        self.use_tiling = bool(use_tiling)

        # Load Models via the clean Committee structure
        self.experts = ExpertCommittee(person_model, head_model, device)

    def process_image(self, image_path, output_image_dir):
        raw_img = cv2.imread(image_path)
        if raw_img is None: 
            raise ValueError(f"Could not read image: {image_path}")
        H, W = raw_img.shape[:2]

        all_detections = []

        # --- 1. MACRO PASS ---
        print(f"  -> Extracting Macro Pass (Full Resolution)...")
        # We pass the full image directly.
        self._run_inference_on_crop(raw_img, 0, 0, H, all_detections, is_macro=True)

        # --- 2. MICRO PASS (Tiling) ---
        if self.use_tiling:
            print(f"  -> Extracting Micro Pass (SAHI)...")
            tiles = generate_tiles(H, W, self.tile_size, self.tile_overlap)
            for (x1, y1, x2, y2) in tiles:
                tile = raw_img[y1:y2, x1:x2]
                self._run_inference_on_crop(tile, x1, y1, H, all_detections, is_macro=False)

        # --- 3. FILTERING & NMS ---
        final_dets = self._filter_and_merge(all_detections, W, H)

        # --- 4. OUTPUT GENERATION ---
        annotated = draw_annotations(raw_img, final_dets)
        annot_name = f"annotated_{os.path.basename(image_path)}"
        os.makedirs(output_image_dir, exist_ok=True)
        cv2.imwrite(os.path.join(output_image_dir, annot_name), annotated)

        return {
            "schema_version": "3.1_Modular_Restored",
            "image_filename": os.path.basename(image_path),
            "image_path": image_path,
            "image_width": int(W),
            "image_height": int(H),
            "timestamp": datetime.utcnow().isoformat(),
            "student_count": 0, 
            "detections": final_dets
        }

    def _run_inference_on_crop(self, crop, offset_x, offset_y, orig_h, results, is_macro):
        # We use the tile size for YOLO inferences to maintain scale consistency
        size = self.tile_size

        # Body
        bodies = self.experts.predict_body(crop, size)
        for b in bodies.boxes:
            if int(b.cls[0]) == 0:
                self._add_det(b.xyxy[0].tolist(), float(b.conf[0]), 'body', offset_x, offset_y, orig_h, results)

        # Head
        heads = self.experts.predict_head(crop, size)
        if heads:
            for b in heads.boxes:
                self._add_det(b.xyxy[0].tolist(), float(b.conf[0]), 'head', offset_x, offset_y, orig_h, results)

        # Face (InsightFace internally handles its own sizing)
        faces = self.experts.predict_face(crop)
        for f in faces:
            try:
                conf = float(f.det_score) if hasattr(f, "det_score") else 1.0
                kps = f.kps.copy() if hasattr(f, "kps") and f.kps is not None else None
                if kps is not None:
                    kps[:, 0] += offset_x
                    kps[:, 1] += offset_y
                
                self._add_det(f.bbox.tolist(), conf, 'face', offset_x, offset_y, orig_h, results, kps=kps.tolist() if kps is not None else None)
            except Exception: 
                continue

    def _add_det(self, box, conf, dtype, ox, oy, orig_h, results, kps=None):
        """Calculates global coordinates and applies the adaptive threshold."""
        x1, y1, x2, y2 = box[0]+ox, box[1]+oy, box[2]+ox, box[3]+oy
        
        # Adaptive threshold based on global Y coordinates
        if conf >= get_adaptive_thresh(y1, y2, orig_h):
            det = {"type": dtype, "bbox": [x1, y1, x2, y2], "score": conf}
            if kps: 
                det["landmarks"] = kps
            results.append(det)

    def _filter_and_merge(self, detections, W, H):
        """Applies NMS per class and formats to your exact JSON spec."""
        final_list = []
        det_id = 1
        
        for dtype in ['body', 'head', 'face']:
            type_dets = [d for d in detections if d['type'] == dtype]
            if not type_dets: continue
            
            boxes = [d['bbox'] for d in type_dets]
            scores = [d['score'] for d in type_dets]
            
            keep_idx = nms_boxes(boxes, scores, self.iou_thresh_nms)
            
            for i in keep_idx:
                dbbox = boxes[i]
                base_dict = {
                    "detection_id": det_id,
                    "type": dtype,
                    "source": "modular_sahi",
                    "score": float(scores[i]),
                    "bbox": [float(dbbox[0]), float(dbbox[1]), float(dbbox[2]), float(dbbox[3])],
                    "bbox_xywh": bbox_to_xywh(dbbox),
                    "bbox_norm": normalize_bbox(dbbox, W, H),
                    "center": [float((dbbox[0]+dbbox[2]) / 2.0), float((dbbox[1]+dbbox[3]) / 2.0)],
                    "area": float(max(0.0, (dbbox[2]-dbbox[0]) * (dbbox[3]-dbbox[1]))),
                    "landmarks": type_dets[i].get("landmarks", None),
                }
                final_list.append(base_dict)
                det_id += 1
                
        return final_list