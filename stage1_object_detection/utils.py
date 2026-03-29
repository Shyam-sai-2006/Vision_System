import cv2
import numpy as np

# -------------------------------
# NUMPY SAFE JSON SERIALIZER
# -------------------------------
def convert_numpy(obj):
    import numpy as _np
    if isinstance(obj, _np.integer):
        return int(obj)
    elif isinstance(obj, _np.floating):
        return float(obj)
    elif isinstance(obj, _np.ndarray):
        return obj.tolist()
    return obj

# -------------------------------
# IOU / NMS / BBOX UTILS
# -------------------------------
def compute_iou(boxA, boxB):
    """ box: [x1,y1,x2,y2] """
    xA = max(float(boxA[0]), float(boxB[0]))
    yA = max(float(boxA[1]), float(boxB[1]))
    xB = min(float(boxA[2]), float(boxB[2]))
    yB = min(float(boxA[3]), float(boxB[3]))

    interW = max(0.0, xB - xA)
    interH = max(0.0, yB - yA)
    interArea = interW * interH

    boxAArea = max(0.0, float(boxA[2]) - float(boxA[0])) * max(0.0, float(boxA[3]) - float(boxA[1]))
    boxBArea = max(0.0, float(boxB[2]) - float(boxB[0])) * max(0.0, float(boxB[3]) - float(boxB[1]))

    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou

def bbox_to_xywh(bbox):
    return [bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]]

def normalize_bbox(bbox, w, h):
    if not w or not h: return bbox
    return [bbox[0]/w, bbox[1]/h, bbox[2]/w, bbox[3]/h]

def nms_boxes(boxes, scores, iou_threshold=0.5):
    """
    Robust NMS to handle duplicate boxes created at the edges of overlapping SAHI tiles.
    """
    if len(boxes) == 0:
        return []
    
    # cv2.dnn.NMSBoxes expects [x, y, w, h]
    boxes_cv = []
    for b in boxes:
        boxes_cv.append([float(b[0]), float(b[1]), float(b[2]-b[0]), float(b[3]-b[1])])
        
    # We pass 0.0 for score_threshold because we already filtered scores adaptively
    indices = cv2.dnn.NMSBoxes(boxes_cv, scores, 0.0, iou_threshold)
    
    if len(indices) > 0:
        return indices.flatten().tolist()
    return []

def draw_annotations(image, detections):
    img = image.copy()
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        conf = det.get("score", 0.0)
        label = f"{det['type']} {conf:.2f}"
        
        color = (0, 255, 0) # Body = Green
        if det["type"] == "face": color = (255, 0, 0) # Face = Blue
        elif det["type"] == "head": color = (0, 0, 255) # Head = Red
            
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img