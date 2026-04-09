"""Warehouse grid helper for 10x10 layout problems."""

import json
from pathlib import Path


def load_warehouse(problem_path: str = "data/problem.json") -> dict:
    """Load warehouse problem and return structured data."""
    data = json.loads(Path(problem_path).read_text())
    adj = {int(k): v for k, v in data["adjacency"].items()}
    return {
        "rows": data["grid_rows"],
        "cols": data["grid_cols"],
        "num_cells": data["num_cells"],
        "blocked": set(data["blocked_cells"]),
        "dock": data["dock_cell"],
        "station": data["station_cell"],
        "fridge_size": data["fridge_size"],
        "corridor_size": data["corridor_size"],
        "required_fridge": set(data["required_fridge_cells"]),
        "adjacency": adj,
    }


def cell_to_coord(cell_id: int, cols: int = 10) -> tuple[int, int]:
    """Convert cell ID to (row, col)."""
    return cell_id // cols, cell_id % cols


def coord_to_cell(row: int, col: int, cols: int = 10) -> int:
    """Convert (row, col) to cell ID."""
    return row * cols + col


def get_neighbors(cell_id: int, rows: int = 10, cols: int = 10) -> list[int]:
    """Get 4-connected neighbors."""
    r, c = cell_to_coord(cell_id, cols)
    neighbors = []
    if r > 0: neighbors.append(coord_to_cell(r - 1, c, cols))
    if r < rows - 1: neighbors.append(coord_to_cell(r + 1, c, cols))
    if c > 0: neighbors.append(coord_to_cell(r, c - 1, cols))
    if c < cols - 1: neighbors.append(coord_to_cell(r, c + 1, cols))
    return neighbors


def print_warehouse(fridge: set[int], corridor: set[int],
                    blocked: set[int] = None, dock: int = -1, station: int = -1,
                    rows: int = 10, cols: int = 10) -> str:
    """Pretty-print warehouse layout."""
    lines = []
    for r in range(rows):
        row_str = ""
        for c in range(cols):
            cell = coord_to_cell(r, c, cols)
            if blocked and cell in blocked:
                row_str += "X "
            elif cell == dock:
                row_str += "D "
            elif cell == station:
                row_str += "S "
            elif cell in corridor:
                row_str += "C "
            elif cell in fridge:
                row_str += "F "
            else:
                row_str += ". "
        lines.append(row_str)
    return "\n".join(lines)
