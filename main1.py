import os
from stage1_object_detection.run_stage1 import run_stage1
from stage1_object_detection.postprocess import dedupe_all_records
from stage2_reasoning.run_stage2 import run_stage2

# Configuration
INPUT_DIR = "input"
OUTPUT_DIR_S1 = "output/stage1_output"
OUTPUT_DIR_S2 = "output/stage2_output"

def main():
    # --- STAGE 1: Detection ---
    print("--- STARTING STAGE 1: DETECTION ---")
    run_stage1(INPUT_DIR, OUTPUT_DIR_S1, person_model="yolov8x.pt")
    
    # --- STAGE 1.5: Deduplication ---
    print("--- STARTING STAGE 1.5: DEDUPLICATION ---")
    s1_json = os.path.join(OUTPUT_DIR_S1, "detections.json")
    dedupe_all_records(s1_json, OUTPUT_DIR_S1)

    # --- STAGE 2: Reasoning ---
    print("--- STARTING STAGE 2: SPATIAL ANALYTICS ---")
    dedup_json = os.path.join(OUTPUT_DIR_S1, "detections_dedup.json")
    run_stage2(dedup_json, OUTPUT_DIR_S2)

    print("--- ALL STAGES COMPLETE ---")

if __name__ == "__main__":
    main()