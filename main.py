# main.py
import os
from stage1_object_detection.run_stage1 import run_stage1
from stage1_object_detection.postprocess import dedupe_all_records

# CONFIGURATION
INPUT_DIR = "input"
OUTPUT_DIR_S1 = "output/stage1_output"

def main():
    # Ensure directories exist
    os.makedirs(OUTPUT_DIR_S1, exist_ok=True)

    # --- STEP 1: MULTI-SCALE DETECTION ---
    print("\n--- STARTING STAGE 1: DETECTION (WITH SNIPPING) ---")
    # This calls your detector, which now uses the fixed generate_tiles
    run_stage1(INPUT_DIR, OUTPUT_DIR_S1, person_model="yolov8x.pt")
    
    # --- STEP 2: SPATIAL DEDUPLICATION ---
    print("\n--- STARTING STAGE 1.5: DEDUPLICATION (CONTAINMENT LOGIC) ---")
    s1_json = os.path.join(OUTPUT_DIR_S1, "stage1_detections.json")
    dedupe_all_records(s1_json, OUTPUT_DIR_S1)

    print("\n--- ALL STAGES COMPLETE ---")

if __name__ == "__main__":
    main()