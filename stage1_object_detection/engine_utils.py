import numpy as np

def get_adaptive_thresh(y_min, y_max, img_height):
    """
    Relaxes confidence requirements for the back row.
    Higher 'y' (bottom of image) requires higher confidence.
    """
    y_center = (y_min + y_max) / 2.0
    relative_y = y_center / img_height
    
    if relative_y < 0.45:    # Back Row: More lenient
        return 0.15          
    elif relative_y < 0.75:  # Middle Row
        return 0.25
    else:                    # Front Row: Strict
        return 0.35          

def generate_tiles(img_h, img_w, tile_size=1024, overlap=0.40):
    """
    Multi-Scale Tiling Logic:
    1. Standard Scale: Covers the whole image for general context.
    2. Micro Scale (Snipping): 512px tiles for the back row to increase pixel density.
    """
    tiles = []
    
    # --- LAYER 1: STANDARD SCALE (Context) ---
    size_std = int(tile_size)
    step_std = int(size_std * (1.0 - overlap))
    for y in range(0, img_h, step_std):
        for x in range(0, img_w, step_std):
            x2, y2 = min(x + size_std, img_w), min(y + size_std, img_h)
            x1, y1 = max(0, x2 - size_std), max(0, y2 - size_std)
            tiles.append((x1, y1, x2, y2))

    # --- LAYER 2: MICRO SCALE (Your 'Snipping' Theory) ---
    # Focuses only on the top 50% of the image (the back rows)
    size_micro = 512
    step_micro = int(size_micro * (1.0 - overlap))
    for y in range(0, int(img_h * 0.5), step_micro):
        for x in range(0, img_w, step_micro):
            x2, y2 = min(x + size_micro, img_w), min(y + size_micro, img_h)
            x1, y1 = max(0, x2 - size_micro), max(0, y2 - size_micro)
            tiles.append((x1, y1, x2, y2))
            
    # Remove duplicate tiles if any
    unique_tiles = list(set(tiles))
    return unique_tiles