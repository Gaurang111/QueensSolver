# Queens Solver

Automatically solves the LinkedIn Queens puzzle from a screenshot. Take a screenshot of the board, and the solver finds the solution in under a second and overlays the queen positions on the original image.

![Pipeline overview](pipeline.png)
*Left to right: original board, grayscale, detected grid lines, cell sample areas, 2D region array, final solution*

---

## How it works

The solver runs as a background process watching your clipboard. The full pipeline has 6 steps:

**1. Clipboard capture**
The script polls the clipboard every second using `ImageGrab.grabclipboard()`. Each new image is fingerprinted with an MD5 hash (resized to 64×64 first) so the same screenshot isn't processed twice.

**2. Grid line detection**
The image is converted to grayscale and thresholded at pixel value 60 to isolate the dark grid lines. Column-wise and row-wise means of this binary mask produce score arrays that spike at grid boundaries. Contiguous spike positions are clustered and averaged to get precise X and Y line coordinates.

**3. Cell color sampling**
For each cell, the inner 50% of pixels (trimming 25% from each edge) are averaged into a single RGB color. This avoids sampling the border lines which would skew the color reading.

**4. Region grouping**
Cell colors are grouped by Euclidean distance in RGB space. Any two cells with a color distance below `COLOR_THRESHOLD` (default 25) are assigned the same integer region ID. The result is an N×N integer matrix, which is the board representation the solver works with.

**5. Backtracking solver**
A recursive backtracker places queens row by row. For each candidate cell it checks three constraints:
- Column not already occupied
- Region not already occupied
- No adjacency (including diagonals) with any placed queen

On a valid placement it recurses to the next row. On a dead end it backtracks and tries the next column.

**6. Solution overlay**
Queen positions are mapped back to pixel coordinates using the original grid line positions. A filled blue circle with a white "Q" label is drawn at the center of each solved cell.

---

## Installation

Requires Python 3.8+.

```bash
pip install opencv-python numpy pillow
```

On Linux you may also need:
```bash
sudo apt install xclip
pip install pillow[xclip]
```

---

## Usage

```bash
python queens_solver.py
```

The script starts watching your clipboard and prints:

```
Watching clipboard...
Use Win + Shift + S to screenshot the Queens board.
Press Ctrl+C to stop.
```

Take a screenshot of the Queens board (the full grid, nothing else). The solver picks it up within one second, prints the solution coordinates, and opens the result image.

```
Solution:
[(1, 3), (2, 5), (3, 1), (4, 4), (5, 2)]
```

Press `Ctrl+C` to stop.

---

## Configuration

At the top of `queens_solver.py`:

| Variable | Default | Description |
|---|---|---|
| `COLOR_THRESHOLD` | `25` | Max Euclidean RGB distance to consider two cells the same region. Increase if regions are being split incorrectly. |
| `POLL_SECONDS` | `1` | How often to check the clipboard in seconds. |
| `SHOW_STEPS` | `True` | `True` opens the 3×2 pipeline image showing all steps. `False` opens only the final solution overlay. |

---

## Output modes

**`SHOW_STEPS = True`**: opens a single 3×2 image showing the full pipeline:

```
[ 1. Original ]  [ 2. Grayscale ]  [ 3. Grid lines  ]
[ 4. Sample areas]  [ 5. 2D array ]  [ 6. Solution   ]
```

**`SHOW_STEPS = False`**: opens only the solved board with queen markers.

---

## File structure

```
queens_solver.py       main script, run this
README.md              this file
pipeline.png           example pipeline image (replace with your own)
```

---

## Requirements

- Python 3.8+
- opencv-python
- numpy
- Pillow
- Windows, macOS, or Linux with clipboard access