import numpy as np
from PIL import Image, ImageDraw
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from multiprocessing import shared_memory
from scipy.spatial import Voronoi
from shapely.geometry import Polygon
from shapely.ops import unary_union


def generate_voronoi_points(image_size, num_points=None, spacing=None):
    """
    Generates random points for Voronoi diagram.
    
    Args:
        image_size: (width, height) tuple
        num_points: Number of Voronoi cells (optional)
        spacing: Approximate spacing between points (optional, alternative to num_points)
    
    Returns:
        Array of points for Voronoi diagram
    """
    width, height = image_size
    
    if spacing is not None:
        # Calculate number of points based on spacing
        num_points = int((width * height) / (spacing ** 2))
    elif num_points is None:
        # Default: roughly 20x20 cells
        num_points = int((width * height) / (20 ** 2))
    
    # Generate random points within the image bounds
    points = np.random.rand(num_points, 2)
    points[:, 0] *= width
    points[:, 1] *= height
    
    # Add boundary points to ensure full coverage
    margin = max(width, height)
    boundary_points = [
        [-margin, -margin],
        [width + margin, -margin],
        [width + margin, height + margin],
        [-margin, height + margin],
        [width / 2, -margin],
        [width + margin, height / 2],
        [width / 2, height + margin],
        [-margin, height / 2],
    ]
    
    points = np.vstack([points, boundary_points])
    
    return points


def voronoi_regions(points, image_size):
    """
    Computes Voronoi regions and clips them to image bounds.
    
    Args:
        points: Array of seed points
        image_size: (width, height) tuple
    
    Returns:
        List of polygon vertices for each region
    """
    width, height = image_size
    vor = Voronoi(points)
    
    regions = []
    image_bounds = Polygon([(0, 0), (width, 0), (width, height), (0, height)])
    
    for region_index in vor.point_region[:len(points) - 8]:  # Exclude boundary points
        region = vor.regions[region_index]
        
        if -1 in region or len(region) == 0:
            # Skip infinite or empty regions
            continue
        
        # Get vertices of the Voronoi region
        vertices = [vor.vertices[i] for i in region]
        
        if len(vertices) < 3:
            continue
        
        try:
            poly = Polygon(vertices)
            
            # Clip to image bounds
            clipped = poly.intersection(image_bounds)
            
            if clipped.is_empty or clipped.area < 1:
                continue
            
            # Extract coordinates
            if hasattr(clipped, 'exterior'):
                coords = list(clipped.exterior.coords[:-1])  # Remove duplicate last point
                if len(coords) >= 3:
                    regions.append(coords)
            elif hasattr(clipped, 'geoms'):
                # Handle multipolygon case
                for geom in clipped.geoms:
                    if hasattr(geom, 'exterior'):
                        coords = list(geom.exterior.coords[:-1])
                        if len(coords) >= 3:
                            regions.append(coords)
        except Exception:
            # Skip problematic regions
            continue
    
    return regions


# Shared-memory globals used by worker processes
_shared_img = None
_shared_shm = None
_img_shape = None
_img_dtype = None
_img_width = None
_img_height = None


def _init_worker(shm_name, shape, dtype_str, width, height):
    """Initializer for worker processes: attach to existing shared memory."""
    global _shared_img, _shared_shm, _img_shape, _img_dtype, _img_width, _img_height
    existing = shared_memory.SharedMemory(name=shm_name)
    _shared_shm = existing
    _img_dtype = np.dtype(dtype_str)
    _img_shape = tuple(shape)
    _shared_img = np.ndarray(_img_shape, dtype=_img_dtype, buffer=existing.buf)
    _img_width = width
    _img_height = height


def _compute_color(pts, grayscale_flag, dominant_flag, lum_weights_list):
    """Compute fill color for a single Voronoi region using the shared image."""
    from PIL import Image, ImageDraw

    pts = [(float(x), float(y)) for x, y in pts]
    mask = Image.new("L", (_img_width, _img_height), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    mask_np = np.array(mask)
    pixels = _shared_img[mask_np == 255]
    if len(pixels) == 0:
        return (pts, (255, 255, 255))
    lum_weights_arr = np.array(lum_weights_list)
    if grayscale_flag:
        lums = np.dot(pixels, lum_weights_arr)
        if dominant_flag:
            lums_int = np.round(lums).astype(int)
            unique_vals, counts = np.unique(lums_int, return_counts=True)
            dominant_lum = int(unique_vals[np.argmax(counts)])
            return (pts, (dominant_lum, dominant_lum, dominant_lum))
        else:
            mean_lum = int(np.round(np.mean(lums)))
            return (pts, (mean_lum, mean_lum, mean_lum))
    else:
        if dominant_flag:
            unique_colors, counts = np.unique(pixels, axis=0, return_counts=True)
            dominant_idx = np.argmax(counts)
            color = tuple(int(c) for c in unique_colors[dominant_idx])
            return (pts, color)
        else:
            mean_color = np.mean(pixels, axis=0).astype(int)
            color = tuple(int(c) for c in mean_color)
            return (pts, color)


def voronoi_pixelate(
    input_path,
    output_path,
    num_points=None,
    spacing=20,
    use_dominant_color=False,
    grayscale=False,
    workers=None,
    seed=None,
):
    """
    Transforms the image into a mosaic of Voronoi regions.

    Args:
        input_path: Input image path
        output_path: Output image path
        num_points: Number of Voronoi cells (optional)
        spacing: Approximate spacing between points (default: 20)
        use_dominant_color: If True, use the most frequent color instead of the mean
        grayscale: If True, output will be in grayscale
        workers: Number of worker processes (None = auto)
        seed: Random seed for reproducibility (optional)
    """
    if seed is not None:
        np.random.seed(seed)
    
    img = Image.open(input_path).convert("RGB")
    width, height = img.size
    
    # Generate Voronoi diagram
    points = generate_voronoi_points((width, height), num_points=num_points, spacing=spacing)
    regions = voronoi_regions(points, (width, height))
    
    img_np = np.array(img)
    out_img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(out_img)

    # Weights for luminance calculation (Rec. 601 / ITU-R BT.601)
    lum_weights = np.array([0.299, 0.587, 0.114])

    # Run sequentially when only one worker is requested
    if workers is not None and int(workers) <= 1:
        for pts in regions:
            mask = Image.new("L", (width, height), 0)
            ImageDraw.Draw(mask).polygon(pts, fill=255)
            mask_np = np.array(mask)
            pixels = img_np[mask_np == 255]
            if len(pixels) == 0:
                color = (255, 255, 255)
            else:
                if grayscale:
                    lums = np.dot(pixels, lum_weights)
                    if use_dominant_color:
                        lums_int = np.round(lums).astype(int)
                        unique_vals, counts = np.unique(lums_int, return_counts=True)
                        dominant_lum = int(unique_vals[np.argmax(counts)])
                        color = (dominant_lum, dominant_lum, dominant_lum)
                    else:
                        mean_lum = int(np.round(np.mean(lums)))
                        color = (mean_lum, mean_lum, mean_lum)
                else:
                    if use_dominant_color:
                        unique_colors, counts = np.unique(
                            pixels, axis=0, return_counts=True
                        )
                        dominant_idx = np.argmax(counts)
                        color = tuple(int(c) for c in unique_colors[dominant_idx])
                    else:
                        mean_color = np.mean(pixels, axis=0).astype(int)
                        color = tuple(int(c) for c in mean_color)
            draw.polygon(pts, fill=color)
        out_img.save(output_path)
        return

    # Create shared memory for parallel processing
    dtype = img_np.dtype
    shape = img_np.shape
    shm = shared_memory.SharedMemory(create=True, size=img_np.nbytes)
    try:
        shm_img = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        shm_img[:] = img_np[:]

        # Dispatch tasks to worker pool
        if workers is None:
            num_workers = max(1, multiprocessing.cpu_count() - 1)
        else:
            num_workers = max(1, int(workers))
        
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_worker,
            initargs=(shm.name, shape, str(dtype), width, height)
        ) as exec:
            futures = [
                exec.submit(
                    _compute_color,
                    tuple(pts),
                    grayscale,
                    use_dominant_color,
                    lum_weights.tolist()
                )
                for pts in regions
            ]
            for fut in as_completed(futures):
                pts_res, color = fut.result()
                draw.polygon(pts_res, fill=color)

        out_img.save(output_path)
    finally:
        try:
            shm.close()
            shm.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print(
            "Usage: python voronoi_pixelate.py input_image output_image [spacing] [--points=N] [--dominant] [--grayscale] [--workers=N] [--seed=N]"
        )
        print("  spacing: Approximate spacing between Voronoi cells (default: 20)")
        print("  --points=N: Number of Voronoi cells (alternative to spacing)")
        print("  --dominant: Use the most frequent color instead of the mean")
        print("  --grayscale: Output in grayscale")
        print("  --workers=N: Number of worker processes to use")
        print("  --seed=N: Random seed for reproducibility")
    else:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        spacing = 20
        num_points = None
        use_dominant_color = False
        grayscale = False
        workers = None
        seed = None

        # Parse arguments
        i = 3
        while i < len(sys.argv):
            arg = sys.argv[i]
            if arg == "--dominant":
                use_dominant_color = True
                i += 1
            elif arg == "--grayscale":
                grayscale = True
                i += 1
            elif arg.startswith("--workers="):
                try:
                    workers = int(arg.split("=", 1)[1])
                except Exception:
                    workers = None
                i += 1
            elif arg.startswith("--points="):
                try:
                    num_points = int(arg.split("=", 1)[1])
                    spacing = None  # Override spacing if points specified
                except Exception:
                    pass
                i += 1
            elif arg.startswith("--seed="):
                try:
                    seed = int(arg.split("=", 1)[1])
                except Exception:
                    pass
                i += 1
            else:
                # Try parsing as spacing
                try:
                    spacing = int(arg)
                except ValueError:
                    pass
                i += 1

        voronoi_pixelate(
            input_path,
            output_path,
            num_points=num_points,
            spacing=spacing,
            use_dominant_color=use_dominant_color,
            grayscale=grayscale,
            workers=workers,
            seed=seed,
        )