# Voronoi Pixelate

This Python tool transforms any image into a mosaic of Voronoi regions, creating a unique organic geometric effect. Each region is colored either by the average color or by the most frequent color in its area.

## Features

- Converts images into a tessellation of Voronoi cells (organic, natural-looking polygons)
- Adjustable cell spacing or exact number of cells
- Option to use the dominant color (most frequent) or the average color for each region
- Option to use grayscale
- Option to use many CPU cores
- Reproducible results with random seed option

## Example

Below is an example using the file `japan.jpg` with a spacing of 100:

**Original image:**

![japan.jpg](japan.jpg)

**Transformed image:**

![japan-transformated.jpg](japan-transformated.jpg)

**Grayscale image:**

![japan-transformated-gray.jpg](japan-transformated-gray.jpg)

## Usage

Install dependencies:

```bash
pip install numpy pillow scipy shapely
```

Or with a virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate.fish  # For Fish shell
# or: source venv/bin/activate  # For Bash/Zsh
pip install numpy pillow scipy shapely
```

Run the script:

```bash
python voronoi_pixelate.py input_image output_image [spacing] [--points=N] [--dominant] [--grayscale] [--workers=N] [--seed=N]
```

- `input_image`: Path to the input image
- `output_image`: Path to the output image
- `spacing`: Approximate spacing between Voronoi cells (default: 20)
- `--points=N`: Number of Voronoi cells (alternative to spacing)
- `--dominant`: Use the most frequent color instead of the mean
- `--grayscale`: Output in grayscale
- `--workers=N`: Number of worker processes to use (e.g. `--workers=4`)
- `--seed=N`: Random seed for reproducible results (e.g. `--seed=42`)

Examples:

```bash
# Basic usage with spacing of 100
python voronoi_pixelate.py japan.jpg japan-transformated.png 100 --workers=4

# Using exact number of cells
python voronoi_pixelate.py japan.jpg japan-transformated.png --points=500 --workers=4

# Grayscale with dominant color
python voronoi_pixelate.py japan.jpg japan-transformated-gray.png 100 --grayscale --dominant

# Reproducible result
python voronoi_pixelate.py japan.jpg japan-transformated.png 100 --seed=42
```

## License

MIT