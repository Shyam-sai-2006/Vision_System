import cv2
import numpy as np

class BEVVisualizer:
    def __init__(self, grid_size=1000):
        self.grid_size = grid_size

    def draw_frame(self, entities):
        """
        Creates a top-down visualization of the classroom floor.
        """
        # Create a blank white canvas
        canvas = np.ones((self.grid_size, self.grid_size, 3), dtype=np.uint8) * 255

        # Draw Grid Lines (for rows)
        for i in range(1, 10):
            y = int(i * (self.grid_size / 10))
            cv2.line(canvas, (0, y), (self.grid_size, y), (200, 200, 200), 1)

        for entity in entities:
            x = int(entity['bev_x'])
            y = int(entity['bev_y'])
            pid = entity['person_id']
            row = entity['assigned_row']
            col = entity['assigned_col']

            # Ensure coordinates stay within canvas bounds
            x = max(0, min(self.grid_size - 1, x))
            y = max(0, min(self.grid_size - 1, y))

            # Draw student as a circle
            color = (255, 0, 0) # Blue for students
            cv2.circle(canvas, (x, y), 15, color, -1)

            # Label with Person ID and Row/Col
            label = f"ID:{pid} (R{row}, C{col})"
            cv2.putText(canvas, label, (x + 20, y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        return canvas