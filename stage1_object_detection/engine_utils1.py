# engine_utils.py

def get_adaptive_thresh(y_min, y_max, img_height):
    """
    Adaptive thresholding based on vertical position.
    Relaxes confidence requirements for smaller, back-row faces.
    """
    y_center = (y_min + y_max) / 2.0
    relative_y = y_center / img_height
    
    if relative_y < 0.45:    # Back Row (Tiny)
        return 0.15          
    elif relative_y < 0.75:  # Middle Row
        return 0.25
    else:                    # Front Row (Giant)
        return 0.35          

def generate_tiles(img_h, img_w, tile_size=1024, overlap=0.40):
    """
    Generates overlapping tiles directly on original image dimensions
    for the SAHI (Slicing Aided Hyper Inference) Micro Pass.
    """
    step = int(tile_size * (1.0 - overlap))
    if step <= 0: step = tile_size
    
    tiles = []
    for y in range(0, max(1, img_h - tile_size + 1), step):
        for x in range(0, max(1, img_w - tile_size + 1), step):
            x2, y2 = min(x + tile_size, img_w), min(y + tile_size, img_h)
            x1, y1 = max(0, x2 - tile_size), max(0, y2 - tile_size)
            tiles.append((x1, y1, x2, y2))
    return tiles