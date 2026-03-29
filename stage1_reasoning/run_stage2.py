import os
import json
from .resolver import Stage2Resolver

def run_stage2(stage1_json_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    with open(stage1_json_path, 'r') as f:
        data = json.load(f)

    resolver = Stage2Resolver()
    final_records = []

    for record in data:
        print(f"[stage2] reasoning for {record['image_filename']}...")
        processed_record = resolver.resolve_analytics(record)
        final_records.append(processed_record)

    output_path = os.path.join(output_dir, "final_classroom_report.json")
    with open(output_path, 'w') as f:
        json.dump(final_records, f, indent=4)
    
    print(f"[stage2] Complete. Report saved to {output_path}")
    return final_records