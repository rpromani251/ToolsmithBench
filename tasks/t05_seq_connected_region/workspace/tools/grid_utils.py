"""Grid utility functions for 2D grid problems."""


def cell_to_coord(cell_id: int, cols: int = 8) -> tuple[int, int]:
    """Convert cell ID to (row, col) coordinates."""
    return cell_id // cols, cell_id % cols


def coord_to_cell(row: int, col: int, cols: int = 8) -> int:
    """Convert (row, col) to cell ID."""
    return row * cols + col


def get_neighbors(cell_id: int, rows: int = 8, cols: int = 8) -> list[int]:
    """Get 4-connected neighbors of a cell."""
    r, c = cell_to_coord(cell_id, cols)
    neighbors = []
    if r > 0:
        neighbors.append(coord_to_cell(r - 1, c, cols))
    if r < rows - 1:
        neighbors.append(coord_to_cell(r + 1, c, cols))
    if c > 0:
        neighbors.append(coord_to_cell(r, c - 1, cols))
    if c < cols - 1:
        neighbors.append(coord_to_cell(r, c + 1, cols))
    return neighbors


def print_grid(selected: set[int], blocked: set[int] = None,
               rows: int = 8, cols: int = 8) -> str:
    """Pretty-print a grid with selected and blocked cells."""
    lines = []
    for r in range(rows):
        row_str = ""
        for c in range(cols):
            cell = coord_to_cell(r, c, cols)
            if blocked and cell in blocked:
                row_str += "X "
            elif cell in selected:
                row_str += "# "
            else:
                row_str += ". "
        lines.append(row_str)
    return "\n".join(lines)
