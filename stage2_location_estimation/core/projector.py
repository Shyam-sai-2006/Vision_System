import numpy as np

class InversePerspectiveProjector:
    def __init__(self, config):
        """Loads the pre-calculated Homography Matrix."""
        matrix_data = config.get("homography_matrix")
        if matrix_data is not None:
            self.H = np.array(matrix_data, dtype=np.float32)
            self.is_calibrated = True
        else:
            self.H = None
            self.is_calibrated = False

    def transform_to_floor(self, unified_entities):
        """
        Projects image pixel coordinates (u, v) to physical floor coordinates (X, Y).
        """
        if not self.is_calibrated:
            # If no matrix exists, return entities without floor coordinates
            # This prevents the system from crashing before calibration is complete
            for entity in unified_entities:
                entity["floor_coords"] = None
            return unified_entities

        projected_entities = []
        for entity in unified_entities:
            u, v = entity["anchor"]
            
            # Apply transformation: [X, Y, W]^T = H * [u, v, 1]^T
            point = np.array([u, v, 1.0]).reshape(3, 1)
            transformed = np.dot(self.H, point)
            
            # Normalize to get Euclidean coordinates
            w = transformed[2, 0]
            if w == 0:
                w = 1e-6 # Prevent division by zero anomaly
                
            floor_x = transformed[0, 0] / w
            floor_y = transformed[1, 0] / w

            # Append the new physical coordinates to the entity dictionary
            entity["floor_coords"] = [float(floor_x), float(floor_y)]
            projected_entities.append(entity)

        return projected_entities