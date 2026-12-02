"""Occupancy grid map and conversions between world coordinates and grid cells."""
import numpy as np

FREE = 0
OCCUPIED = 100
UNKNOWN = -1


class GridMap:
    """Occupancy grid with its resolution and origin.

    Conversion methods accept single values or numpy arrays.
    """

    def __init__(self, data, resolution, origin):
        # indexed as data[row, col], i.e. data[y, x]
        self.data = np.asarray(data, dtype=np.int8)
        # the map message stores resolution as float32 (0.02500000037...), which
        # makes floor() fall one cell short exactly on cell borders
        self.resolution = float(str(np.float32(resolution)))
        # world position of the bottom-left corner of the map
        self.origin_x = float(origin[0])
        self.origin_y = float(origin[1])
        self.height, self.width = self.data.shape

    @classmethod
    def from_npz(cls, path):
        """Load a map saved with np.savez (data, resolution, origin)."""
        saved = np.load(path)
        return cls(saved['data'], saved['resolution'], saved['origin'])

    def world_to_grid(self, x, y):
        """World point in metres -> (row, col) of the cell that contains it."""
        # floor, not round: cell i covers [i*res, (i+1)*res)
        col = np.floor((np.asarray(x) - self.origin_x) / self.resolution).astype(int)
        row = np.floor((np.asarray(y) - self.origin_y) / self.resolution).astype(int)
        return row, col

    def grid_to_world(self, row, col):
        """Cell (row, col) -> world coordinates of the cell center."""
        x = self.origin_x + (np.asarray(col) + 0.5) * self.resolution
        y = self.origin_y + (np.asarray(row) + 0.5) * self.resolution
        return x, y

    def in_bounds(self, row, col):
        """True for cells that lie inside the map."""
        row = np.asarray(row)
        col = np.asarray(col)
        return (row >= 0) & (row < self.height) & (col >= 0) & (col < self.width)