# experts.py
from ultralytics import YOLO
from insightface.app import FaceAnalysis

class ExpertCommittee:
    def __init__(self, person_model="yolov8x.pt", head_model=None, device="cuda"):
        # 1. Body Expert
        self.body_model = YOLO(person_model)
        try: self.body_model.to(device)
        except Exception: pass

        # 2. Head Expert
        self.head_model = YOLO(head_model) if head_model else None
        if self.head_model:
            try: self.head_model.to(device)
            except Exception: pass

        # 3. Face Expert
        self.face_model = FaceAnalysis(name="buffalo_l")
        ctx = 0 if device.startswith("cuda") else -1
        self.face_model.prepare(ctx_id=ctx, det_size=(640, 640))

    def predict_body(self, img, size):
        return self.body_model(img, imgsz=size, verbose=False)[0]

    def predict_head(self, img, size):
        if not self.head_model: return None
        return self.head_model(img, imgsz=size, verbose=False)[0]

    def predict_face(self, img):
        return self.face_model.get(img)