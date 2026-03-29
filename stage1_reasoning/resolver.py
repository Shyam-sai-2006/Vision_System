import numpy as np
import cv2
import os
from sklearn.cluster import KMeans

class Stage2Resolver:
    def __init__(self, expected_rows=None, expected_cols=None):
        self.expected_rows = expected_rows
        self.expected_cols = expected_cols

    def estimate_grid(self, detections):
        """
        Uses K-Means clustering on Y-coordinates for Rows and X-coordinates for Columns.
        """
        if not detections:
            return []

        centers = np.array([d["center"] for d in detections])
        
        # Estimate Rows (Y-axis)
        n_rows = self.expected_rows if self.expected_rows else 5 
        n_rows = min(n_rows, len(centers))
        kmeans_y = KMeans(n_clusters=n_rows, n_init=10).fit(centers[:, 1].reshape(-1, 1))
        row_labels = kmeans_y.labels_
        row_centers = sorted(kmeans_y.cluster_centers_.flatten())
        row_map = {old_idx: new_idx + 1 for new_idx, old_idx in enumerate(np.argsort(kmeans_y.cluster_centers_.flatten()))}

        # Estimate Columns (X-axis)
        n_cols = self.expected_cols if self.expected_cols else 6
        n_cols = min(n_cols, len(centers))
        kmeans_x = KMeans(n_clusters=n_cols, n_init=10).fit(centers[:, 0].reshape(-1, 1))
        col_labels = kmeans_x.labels_
        col_map = {old_idx: new_idx + 1 for new_idx, old_idx in enumerate(np.argsort(kmeans_x.cluster_centers_.flatten()))}

        for i, det in enumerate(detections):
            det["row"] = row_map[row_labels[i]]
            det["col"] = col_map[col_labels[i]]
            
            # Simple Engagement Heuristic: 
            # If 'face' is detected, engagement is High. If only 'head' or 'body', engagement is Low.
            det["engagement"] = "High" if det["type"] == "face" else "Low"

        return detections

    def generate_occupancy_heatmap(self, detections, width, height):
        """Creates a low-res occupancy grid for the humanoid's spatial awareness."""
        heatmap = np.zeros((10, 10), dtype=float) # 10x10 abstract grid
        for d in detections:
            x_idx = int((d["center"][0] / width) * 10)
            y_idx = int((d["center"][1] / height) * 10)
            x_idx = min(x_idx, 9)
            y_idx = min(y_idx, 9)
            heatmap[y_idx, x_idx] += 1
        return heatmap.tolist()

    def resolve_analytics(self, record):
        dets = record.get("detections", [])
        W, H = record["image_width"], record["image_height"]
        
        # 1. Spatial Mapping
        mapped_dets = self.estimate_grid(dets)
        
        # 2. Analytics
        stats = {
            "total_students": len(dets),
            "engaged_count": sum(1 for d in mapped_dets if d["engagement"] == "High"),
            "occupancy_grid": self.generate_occupancy_heatmap(mapped_dets, W, H)
        }
        
        record["detections"] = mapped_dets
        record["analytics"] = stats
        return record