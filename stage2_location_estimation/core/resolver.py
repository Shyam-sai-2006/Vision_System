import numpy as np

class SeatingResolver:
    def __init__(self, config):
        self.rows = config.get("grid_dimensions", {}).get("rows", 5)
        self.cols = config.get("grid_dimensions", {}).get("columns", 6)
        self.tolerance = config.get("heuristics", {}).get("seat_snapping_tolerance_pixels", 150.0)

    def assign_seats(self, projected_entities):
        """
        Takes projected physical coordinates and maps them to Grid Rows/Cols.
        """
        valid_coords = [e["floor_coords"] for e in projected_entities if e.get("floor_coords")]
        
        if not valid_coords:
            return projected_entities # Nothing to resolve

        # Convert to numpy array to find the boundaries of the seating area
        coords_array = np.array(valid_coords)
        min_x, max_x = np.min(coords_array[:, 0]), np.max(coords_array[:, 0])
        min_y, max_y = np.min(coords_array[:, 1]), np.max(coords_array[:, 1])

        # Calculate spacing between rows and columns
        col_spacing = (max_x - min_x) / max(1, (self.cols - 1))
        row_spacing = (max_y - min_y) / max(1, (self.rows - 1))

        for entity in projected_entities:
            coords = entity.get("floor_coords")
            if not coords:
                entity["seat"] = "Unknown"
                continue

            x, y = coords

            # Find the closest theoretical column
            if col_spacing == 0:
                col_index = 0
            else:
                col_index = int(round((x - min_x) / col_spacing))
            
            # Find the closest theoretical row
            if row_spacing == 0:
                row_index = 0
            else:
                row_index = int(round((y - min_y) / row_spacing))

            # Constrain to grid boundaries
            col_index = max(0, min(col_index, self.cols - 1))
            row_index = max(0, min(row_index, self.rows - 1))

            # Calculate theoretical center of this assigned seat
            ideal_x = min_x + (col_index * col_spacing)
            ideal_y = min_y + (row_index * row_spacing)

            # Aisle / Motion Check (Distance from ideal seat)
            distance_from_seat = np.sqrt((x - ideal_x)**2 + (y - ideal_y)**2)

            if distance_from_seat > self.tolerance:
                entity["seat"] = "Out of Bounds (Aisle/Motion)"
                entity["row_col"] = None
            else:
                entity["seat"] = f"Row_{row_index + 1}_Col_{col_index + 1}"
                entity["row_col"] = [row_index + 1, col_index + 1]

        return projected_entities