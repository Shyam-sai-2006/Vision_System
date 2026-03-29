# stage1_object_detection/verification_ux.py
import os
import cv2
import csv
import numpy as np

def get_traffic_light_color(score):
    """Returns BGR color based on confidence."""
    if score >= 0.80: return (0, 255, 0)      # Green
    elif score >= 0.50: return (0, 255, 255)  # Yellow
    else: return (0, 0, 255)                  # Red

def cluster_into_rows(students, y_tolerance=50):
    """Groups students into rows based on their Y-center coordinates."""
    if not students: return []
    
    for s in students:
        s['y_center'] = (s['bbox'][1] + s['bbox'][3]) / 2.0
    students.sort(key=lambda x: x['y_center'])
    
    rows = []
    current_row = [students[0]]
    
    for s in students[1:]:
        if abs(s['y_center'] - current_row[-1]['y_center']) <= y_tolerance:
            current_row.append(s)
        else:
            current_row.sort(key=lambda x: x['bbox'][0])
            rows.append(current_row)
            current_row = [s]
            
    if current_row:
        current_row.sort(key=lambda x: x['bbox'][0])
        rows.append(current_row)
        
    return rows

def draw_pip_minimap(snip, original_w, original_h, bbox):
    """Draws a mini-map of the classroom on the top right of the snip."""
    snip_h, snip_w = snip.shape[:2]
    map_w, map_h = 40, 30 
    
    overlay = snip.copy()
    cv2.rectangle(overlay, (snip_w - map_w - 5, 5), (snip_w - 5, map_h + 5), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.6, snip, 0.4, 0, snip)
    
    rel_x = int(((bbox[0] + bbox[2]) / 2.0 / original_w) * map_w)
    rel_y = int(((bbox[1] + bbox[3]) / 2.0 / original_h) * map_h)
    
    dot_x = (snip_w - map_w - 5) + rel_x
    dot_y = 5 + rel_y
    cv2.circle(snip, (dot_x, dot_y), 2, (0, 0, 255), -1)
    return snip

def generate_verification_package(image_path, deduped_students, output_dir):
    """Generates all human-auditable outputs without altering core logic."""
    raw_img = cv2.imread(image_path)
    if raw_img is None: 
        print(f"Warning: Could not read {image_path} for UX generation.")
        return
    
    H, W = raw_img.shape[:2]
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    
    # Create output directories
    pkg_dir = os.path.join(output_dir, f"{base_name}_verification")
    snips_dir = os.path.join(pkg_dir, "individual_snips")
    os.makedirs(snips_dir, exist_ok=True)
    
    rows = cluster_into_rows(deduped_students)
    
    html_rows = ""
    csv_data = [["student_id", "row_num", "confidence", "type", "x1", "y1", "x2", "y2"]]
    doubt_reel = []
    
    snip_size = 150
    all_snips = []
    
    for row_idx, row in enumerate(rows):
        html_rows += f"<h3>Row {row_idx + 1} ({len(row)} students)</h3><div class='row'>"
        
        for student in row:
            box = [int(v) for v in student['bbox']]
            conf = student['confidence']
            sid = student['person_id']
            stype = student['type']
            
            x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])
            snip = raw_img[y1:y2, x1:x2].copy()
            if snip.size == 0: continue
            
            # Resize, add PiP, and add Traffic Light Border
            snip = cv2.resize(snip, (snip_size, snip_size))
            snip = draw_pip_minimap(snip, W, H, box)
            color = get_traffic_light_color(conf)
            cv2.rectangle(snip, (0,0), (snip_size-1, snip_size-1), color, 4)
            cv2.putText(snip, f"ID:{sid} {conf:.2f}", (5, snip_size-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
            
            snip_filename = f"snip_{sid}.jpg"
            cv2.imwrite(os.path.join(snips_dir, snip_filename), snip)
            all_snips.append(snip)
            
            if conf < 0.80:
                doubt_reel.append(snip)
            
            csv_data.append([sid, row_idx+1, f"{conf:.3f}", stype, x1, y1, x2, y2])
            html_rows += f"""
                <div class='snip-card' style='border: 3px solid rgb{color[::-1]};'>
                    <img src='individual_snips/{snip_filename}' width='150'>
                    <p><b>ID:</b> {sid}<br><b>Conf:</b> {conf:.2f}<br><b>Type:</b> {stype.split('_')[-1]}</p>
                </div>
            """
        html_rows += "</div>"
    
    # Save CSV
    with open(os.path.join(pkg_dir, "detections.csv"), 'w', newline='') as f:
        csv.writer(f).writerows(csv_data)
        
    # Generate Montages
    def build_montage(img_list, name):
        if not img_list: return
        cols = 10
        rows_needed = (len(img_list) + cols - 1) // cols
        montage = np.zeros((rows_needed * snip_size, cols * snip_size, 3), dtype=np.uint8)
        for i, s in enumerate(img_list):
            r, c = divmod(i, cols)
            montage[r*snip_size:(r+1)*snip_size, c*snip_size:(c+1)*snip_size] = s
        cv2.imwrite(os.path.join(pkg_dir, name), montage)

    build_montage(all_snips, "summary_montage.jpg")
    build_montage(doubt_reel, "doubt_reel.jpg")
        
    # Generate HTML
    html_content = f"""
    <html>
    <head>
        <title>Audit Report: {base_name}</title>
        <style>
            body {{ font-family: Arial, sans-serif; background: #1e1e1e; color: #fff; padding: 20px; }}
            .row {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 20px; padding: 10px; background: #2a2a2a; border-radius: 5px; }}
            .snip-card {{ background: #333; padding: 5px; text-align: center; border-radius: 4px; }}
            .snip-card p {{ margin: 5px 0 0 0; font-size: 12px; }}
            h3 {{ border-bottom: 1px solid #444; padding-bottom: 5px; }}
        </style>
    </head>
    <body>
        <h2>Verification Dashboard: {base_name}</h2>
        <p><a href="summary_montage.jpg" target="_blank">View Full Montage</a> | <a href="doubt_reel.jpg" target="_blank">View Doubt Reel</a> | <a href="detections.csv">Download CSV</a></p>
        {html_rows}
    </body>
    </html>
    """
    with open(os.path.join(pkg_dir, "audit_report.html"), 'w') as f:
        f.write(html_content)
        
    print(f"  -> Generated verification package at: {pkg_dir}")