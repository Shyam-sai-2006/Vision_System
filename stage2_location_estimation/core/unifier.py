import numpy as np

class SpatialUnifier:
    def __init__(self, config):
        """Initializes with heuristics from the classroom config."""
        self.threshold = config.get("heuristics", {}).get("containment_threshold_iou", 0.65)
        self.head_multiplier = config.get("heuristics", {}).get("head_to_feet_multiplier", 3.5)

    def _get_iou_containment(self, inner_box, outer_box):
        """Calculates the percentage of the inner_box that is inside the outer_box."""
        ix1, iy1, ix2, iy2 = inner_box
        ox1, oy1, ox2, oy2 = outer_box

        x_left = max(ix1, ox1)
        y_top = max(iy1, oy1)
        x_right = min(ix2, ox2)
        y_bottom = min(iy2, oy2)

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        inner_area = (ix2 - ix1) * (iy2 - iy1)
        return intersection_area / inner_area if inner_area > 0 else 0

    def unify_frame_detections(self, detections, frame_id="frame_0"):
        """
        Processes raw Stage 1 JSON into unique Person entities with a single anchor point.
        Updated to use 'type' instead of 'class' to match the Stage 1 JSON schema.
        """
        bodies = [d for d in detections if d.get('type') == 'body']
        heads = [d for d in detections if d.get('type') == 'head']
        faces = [d for d in detections if d.get('type') == 'face']

        unified_entities = []
        used_heads = set()
        used_faces = set()

        # Step 1: Base everything around detected bodies first
        for b_idx, body in enumerate(bodies):
            entity = {
                "temp_id": f"{frame_id}_p{b_idx}",
                "body": body['bbox'], 
                "head": None, 
                "face": None
            }
            
            # Find contained head
            for h_idx, head in enumerate(heads):
                if h_idx not in used_heads and self._get_iou_containment(head['bbox'], body['bbox']) > self.threshold:
                    entity["head"] = head['bbox']
                    used_heads.add(h_idx)
                    break # One head per body
            
            # Find contained face
            for f_idx, face in enumerate(faces):
                if f_idx not in used_faces and self._get_iou_containment(face['bbox'], body['bbox']) > self.threshold:
                    entity["face"] = face['bbox']
                    used_faces.add(f_idx)
                    break
            
            entity["anchor"] = self._calculate_anchor(entity)
            unified_entities.append(entity)

        # Step 2: Catch "Floating Heads" (bodies occluded by desks)
        for h_idx, head in enumerate(heads):
            if h_idx not in used_heads:
                entity = {
                    "temp_id": f"{frame_id}_h{h_idx}",
                    "body": None, 
                    "head": head['bbox'], 
                    "face": None
                }
                
                # Check if a face belongs to this standalone head
                for f_idx, face in enumerate(faces):
                    if f_idx not in used_faces and self._get_iou_containment(face['bbox'], head['bbox']) > self.threshold:
                        entity["face"] = face['bbox']
                        used_faces.add(f_idx)
                
                entity["anchor"] = self._calculate_anchor(entity)
                unified_entities.append(entity)

        # Filter out any anomalies that failed to generate an anchor
        return [e for e in unified_entities if e["anchor"] is not None]

    def _calculate_anchor(self, entity):
        """Calculates the ultimate (x, y) ground contact point for Homography."""
        if entity["body"]:
            x1, y1, x2, y2 = entity["body"]
            return [float((x1 + x2) / 2), float(y2)] # Bottom center of the body box
        
        if entity["head"]:
            x1, y1, x2, y2 = entity["head"]
            head_height = y2 - y1
            # Push the anchor down to estimate where the chair/feet are
            return [float((x1 + x2) / 2), float(y2 + (head_height * self.head_multiplier))] 
        
        return None