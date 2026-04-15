import os
import json
from core.unifier import SpatialUnifier
from core.projector import InversePerspectiveProjector
from core.resolver import SeatingResolver

def run_stage2_pipeline(stage1_json_path, output_dir, config_path):
    print("--- Starting Stage 2: Location Estimation ---")
    
    # 1. Load Configuration
    with open(config_path, 'r') as f:
        config = json.load(f)
    print(f"Loaded config for: {config.get('classroom_name', 'Unknown Room')}")
    
    # 2. Load Raw Stage 1 Data
    with open(stage1_json_path, 'r') as f:
        image_data_list = json.load(f)
    
    print(f"Loaded {len(image_data_list)} image entries from Stage 1.")

    # 3. Initialize Core Modules
    unifier = SpatialUnifier(config)
    projector = InversePerspectiveProjector(config)
    resolver = SeatingResolver(config)

    all_processed_results = []

    # 4. Process Each Image Frame
    for image_entry in image_data_list:
        filename = image_entry.get("image_filename", "unknown_frame")
        raw_boxes = image_entry.get("detections", [])
        
        print(f"\nProcessing {filename}: Found {len(raw_boxes)} total boxes.")

        # Step A: Unify boxes into distinct 'People'
        unified_people = unifier.unify_frame_detections(raw_boxes, frame_id=filename)
        
        # Step B: Project to Bird's Eye View Floor Map
        projected_people = projector.transform_to_floor(unified_people)
        
        # Step C: Assign to grid rows/columns
        final_seating_data = resolver.assign_seats(projected_people)
        
        # Append to the final report list
        all_processed_results.append({
            "image": filename,
            "timestamp": image_entry.get("timestamp"),
            "seating_report": final_seating_data
        })
        
        print(f"-> Successfully unified and mapped {len(unified_people)} students.")

    # 5. Save Output
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "final_seating_report.json")
    
    with open(output_path, 'w') as f:
        json.dump(all_processed_results, f, indent=4)
    
    print(f"\n--- Success! Report saved to {output_path} ---")

if __name__ == "__main__":
    # Ensure these paths correctly point to your local directories
    STAGE1_INPUT = "../output/stage1_output/stage1_detections.json" 
    STAGE2_OUTPUT = "../output/stage2_output/"
    CONFIG_FILE = "config/classroom_meta.json"

    run_stage2_pipeline(STAGE1_INPUT, STAGE2_OUTPUT, CONFIG_FILE)