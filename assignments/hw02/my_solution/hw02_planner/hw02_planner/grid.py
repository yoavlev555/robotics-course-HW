"""grid.py — the map, and conversions between metres (world) and cells (grid).

Pure numpy, no ROS: this file can be tested offline on raw_map.npz.
"""
import numpy as np

# ---- Cell values used by ROS OccupancyGrid ----
FREE = 0
OCCUPIED = 100
UNKNOWN = -1        # never observed -> we will treat it as occupied


class GridMap:
    """Holds an occupancy grid and converts between world (metres) and grid (row, col)."""

    def __init__(self, data, resolution, origin):
        # 2D table of cells. Index order is [row, col] = [y, x] !
        self.data = np.asarray(data, dtype=np.int8)
        # Side length of one cell in metres (0.025 = 2.5 cm).
        # ROS stores it as float32 (0.02500000037...), which makes floor() land one
        # cell too low on exact cell edges. str(np.float32(...)) gives back '0.025'.
        self.resolution = float(str(np.float32(resolution)))
        # World position (metres) of the map's bottom-left corner
        self.origin_x = float(origin[0])
        self.origin_y = float(origin[1])
        # Number of rows (Y direction) and columns (X direction): 240 x 320
        self.height, self.width = self.data.shape

    @classmethod
    def from_npz(cls, path):
        """Load the map saved by read_map.py (offline testing, no simulation needed)."""
        saved = np.load(path)
        return cls(saved['data'], saved['resolution'], saved['origin'])

    # ------------------------------------------------------------------
    # Conversions. All of them work on single numbers AND on numpy arrays,
    # so later we can convert thousands of points in one call.
    # ------------------------------------------------------------------

    def world_to_grid(self, x, y):
        """Metres (x, y) -> the cell (row, col) that contains this point."""
        # floor, not round: cell i covers [i*res, (i+1)*res)
        col = np.floor((np.asarray(x) - self.origin_x) / self.resolution).astype(int)
        row = np.floor((np.asarray(y) - self.origin_y) / self.resolution).astype(int)
        # Order matters: row (from Y) first, exactly like data[row, col]
        return row, col

    def grid_to_world(self, row, col):
        """Cell (row, col) -> metres (x, y) of the cell's CENTER."""
        # +0.5 moves from the cell's corner to its middle
        x = self.origin_x + (np.asarray(col) + 0.5) * self.resolution
        y = self.origin_y + (np.asarray(row) + 0.5) * self.resolution
        return x, y

    def in_bounds(self, row, col):
        """True where (row, col) is a real cell inside the map."""
        row = np.asarray(row)
        col = np.asarray(col)
        # & = element-wise AND (works for arrays, unlike the word 'and')
        return (row >= 0) & (row < self.height) & (col >= 0) & (col < self.width)