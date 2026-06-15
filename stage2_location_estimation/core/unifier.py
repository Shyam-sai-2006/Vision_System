import numpy as np
import math

class SpatialUnifier:
    def __init__(self, config):
        h = config.get("heuristics", {})
        self.nms_thresh = 0.35 # Lowered for more aggressive merging
        self.head_to_feet_multiplier = h.get("head_to_feet_multiplier", 3.8)
        self.min_confidence = 0.40 # Ignore very weak Stage 1 noise

    def unify_frame_detections(self, detections, frame_id="frame_0"):
        # 1. Initial Noise Filter & Type Separation
        valid_raw = [d for d in detections if d.get('score', 0) > self.min_confidence]
        bodies = self._apply_nms([d for d in valid_raw if d['type'] == 'body'], self.nms_thresh)
        heads = [d for d in valid_raw if d['type'] == 'head']
        faces = [d for d in valid_raw if d['type'] == 'face']

        unified_students = []
        used_heads = set()
        used_faces = set()

        # 2. PROXIMITY-BASED PAIRING (The "Gravity" Rule)
        for b_idx, body in enumerate(bodies):
            b_box = body['bbox']
            b_center_x = (b_box[0] + b_box[2]) / 2
            
            student = {
                "id": f"{frame_id}_s{b_idx}",
                "body": b_box, "head": None, "face": None,
                "confidence": body['score']
            }

            # Find the BEST matching head (Closest to top-center of body)
            best_h_idx = -1
            min_dist = 150 # Max pixel distance to consider a match
            
            for h_idx, head in enumerate(heads):
                if h_idx in used_heads: continue
                h_box = head['bbox']
                h_center_x = (h_box[0] + h_box[2]) / 2
                h_bottom_y = h_box[3]
                
                # Dist from bottom of head to top of body
                dist = math.sqrt((b_center_x - h_center_x)**2 + (b_box[1] - h_bottom_y)**2)
                
                if dist < min_dist:
                    min_dist = dist
                    best_h_idx = h_idx

            if best_h_idx != -1:
                student["head"] = heads[best_h_idx]['bbox']
                used_heads.add(best_h_idx)

            # Match Face to the assigned Head (if head exists)
            if student["head"]:
                for f_idx, face in enumerate(faces):
                    if f_idx not in used_faces and self._is_overlap(face['bbox'], student["head"]):
                        student["face"] = face['bbox']
                        used_faces.add(f_idx)
                        break
            
            student["anchor"] = self._calculate_anchor(student)
            unified_students.append(student)

        # 3. STRICT OCCLUSION RECOVERY (Only keep high-confidence "floating" heads)
        for h_idx, head in enumerate(heads):
            if h_idx not in used_heads and head['score'] > 0.65: # High bar for standalone heads
                student = {
                    "id": f"{frame_id}_h{h_idx}",
                    "body": None, "head": head['bbox'], "face": None,
                    "confidence": head['score']
                }
                student["anchor"] = self._calculate_anchor(student)
                unified_students.append(student)

        return unified_students

    def _apply_nms(self, items, threshold):
        if not items: return []
        sorted_items = sorted(items, key=lambda x: x['score'], reverse=True)
        keep = []
        while sorted_items:
            best = sorted_items.pop(0)
            # Aspect Ratio Filter: Real bodies are usually taller than they are wide
            w = best['bbox'][2] - best['bbox'][0]
            h = best['bbox'][3] - best['bbox'][1]
            if w > (h * 1.5): continue # Skip "bodies" that are too wide (likely desks/tables)
            
            keep.append(best)
            sorted_items = [
                item for item in sorted_items 
                if self._calculate_iou(best['bbox'], item['bbox']) < threshold
            ]
        return keep

    def _calculate_iou(self, boxA, boxB):
        xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
        xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
        inter = max(0, xB - xA) * max(0, yB - yA)
        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return inter / float(areaA + areaB - inter) if (areaA+areaB-inter) > 0 else 0

    def _is_overlap(self, inner, outer):
        # Checks if two boxes touch at all
        return not (inner[2] < outer[0] or inner[0] > outer[2] or inner[3] < outer[1] or inner[1] > outer[3])

    def _calculate_anchor(self, student):
        if student["body"]:
            return [(student["body"][0] + student["body"][2]) / 2, student["body"][3]]
        if student["head"]:
            h = student["head"][3] - student["head"][1]
            return [(student["head"][0] + student["head"][2]) / 2, student["head"][3] + (h * self.head_to_feet_multiplier)]
        return None