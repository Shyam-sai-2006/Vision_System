import os
import json
from .detector import Stage1Detector
from .utils import convert_numpy

def run_stage1(input_dir="input", 
               output_dir="output/stage1_raw", 
               person_model="yolov8x.pt",
               head_model=None):
    
    # 1. Setup paths
    os.makedirs(output_dir, exist_ok=True)
    image_output_dir = os.path.join(output_dir, "annotated_images")
    os.makedirs(image_output_dir, exist_ok=True)
    
    # 2. Initialize the Improved Detector
    # Note: We enable tiling by default for max accuracy
    detector = Stage1Detector(
        person_model=person_model,
        head_model=head_model,
        use_tiling=True,
        tile_size=1024
    )
    
    results = []
    image_extensions = (".jpg", ".jpeg", ".png", ".bmp")
    input_files = [f for f in os.listdir(input_dir) if f.lower().endswith(image_extensions)]
    
    if not input_files:
        print(f"No images found in {input_dir}")
        return []

    print(f"--- Stage 1: High-Accuracy Detection (SAHI Enabled) ---")
    for filename in input_files:
        img_path = os.path.join(input_dir, filename)
        print(f"Processing: {filename}...")
        
        try:
            # The new detector.process_image handles detection and annotation internally
            image_result = detector.process_image(img_path, image_output_dir)
            results.append(image_result)
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    # 3. Save the RAW JSON results (before deduplication/post-processing)
    output_json_path = os.path.join(output_dir, "stage1_detections.json")
    with open(output_json_path, 'w') as f:
        json.dump(results, f, indent=4, default=convert_numpy)
        
    print(f"--- Stage 1 Complete. Results saved to {output_json_path} ---")
    return results