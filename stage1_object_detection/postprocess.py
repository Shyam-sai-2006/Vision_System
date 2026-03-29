# postprocess.py
import os
import json
import numpy as np
# Import the new UX module
from .verification_ux import generate_verification_package

def is_point_in_box(point, box):
    """Checks if a point [x, y] is inside a bounding box [x1, y1, x2, y2]."""
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]

def build_person_groups(detections):
    """
    Groups Face/Head/Body into 'Students'.
    Priority: Face inside Body > Head inside Body > Standalone Face.
    """
    faces = [d for d in detections if d["type"] == "face"]
    heads = [d for d in detections if d["type"] == "head"]
    bodies = [d for d in detections if d["type"] == "body"]

    students = []
    used_faces = set()
    used_bodies = set()

    # 1. Primary Link: Face inside Body
    for f_idx, f in enumerate(faces):
        f_center = [(f["bbox"][0] + f["bbox"][2]) / 2, (f["bbox"][1] + f["bbox"][3]) / 2]
        for b_idx, b in enumerate(bodies):
            if b_idx not in used_bodies and is_point_in_box(f_center, b["bbox"]):
                students.append({
                    "person_id": len(students) + 1,
                    "type": "student_full",
                    "bbox": b["bbox"], # Use body box for the final student
                    "confidence": f["score"],
                    "components": [f, b]
                })
                used_faces.add(f_idx)
                used_bodies.add(b_idx)
                break

    # 2. Secondary Link: Standalone Face (Common in back rows where body is hidden)
    for f_idx, f in enumerate(faces):
        if f_idx not in used_faces:
            students.append({
                "person_id": len(students) + 1,
                "type": "student_face_only",
                "bbox": f["bbox"],
                "confidence": f["score"],
                "components": [f]
            })

    # 3. Tertiary Link: Standalone Body (Common if face is turned away)
    for b_idx, b in enumerate(bodies):
        if b_idx not in used_bodies:
            students.append({
                "person_id": len(students) + 1,
                "type": "student_body_only",
                "bbox": b["bbox"],
                "confidence": b["score"],
                "components": [b]
            })

    return students

def dedupe_all_records(input_json_path, output_dir):
    """
    Reads the raw detection JSON, groups them into students, 
    and triggers the verification UX package.
    """
    if not os.path.exists(input_json_path):
        print(f"Error: Could not find {input_json_path}")
        return

    with open(input_json_path, 'r') as f:
        data = json.load(f)

    print(f"--- Processing {len(data)} images for Human Verification Package ---")

    for record in data:
        original_dets = record.get("detections", [])
        
        # Core grouping logic
        grouped_students = build_person_groups(original_dets)
        
        # Update record metadata
        record["detections"] = grouped_students
        record["student_count"] = len(grouped_students)
        
        # --- UX VERIFICATION TRIGGER ---
        # This generates the HTML, Snips, CSV, and Montages
        image_path = record.get("image_path")
        if image_path and os.path.exists(image_path):
            generate_verification_package(image_path, grouped_students, output_dir)
        else:
            print(f"Warning: Original image not found at {image_path}. Skipping visual audit generation.")
        # -------------------------------

    # Save the updated JSON
    output_path = os.path.join(output_dir, "detections_dedup.json")
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=4)
        
    print(f"\n--- Stage 1.5 Complete ---")
    print(f"Final Count JSON: {output_path}")
    print(f"Audit Packages generated in: {output_dir}")