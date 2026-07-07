"""
Graph construction for inter-patch relationships.

Given a grid of N patches (e.g., 14x14 = 196 for ViT-B/16),
build edge_index for GNN routing.

Three strategies from the paper:
  1. Spatial Adjacency: 8-connectivity on the 2D grid
  2. Radius: connect patches within Euclidean distance r_th
  3. Fully Connected: all-to-all (expensive)

Self-loops are added explicitly for every graph type.
"""

import torch
from typing import Literal


def _with_self_loops(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Append i -> i edges for all nodes."""
    loops = torch.arange(num_nodes, dtype=torch.long)
    self_loops = torch.stack([loops, loops], dim=0)
    if edge_index.numel() == 0:
        return self_loops.contiguous()
    return torch.cat([edge_index, self_loops], dim=1).contiguous()


def build_spatial_edges(grid_size: int = 14) -> torch.Tensor:
    """
    Build 8-connectivity spatial adjacency graph on a grid_size x grid_size grid.

    Each patch connects to its 8 immediate neighbors (including diagonals)
    plus an explicit self-loop.

    Returns:
        edge_index: [2, num_edges] LongTensor
    """
    edges = []
    for r in range(grid_size):
        for c in range(grid_size):
            node = r * grid_size + c
            # 8 neighbors: up, down, left, right, and 4 diagonals
            for dr, dc in [(-1, -1), (-1, 0), (-1, 1),
                           (0, -1),           (0, 1),
                           (1, -1),  (1, 0),  (1, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    neighbor = nr * grid_size + nc
                    edges.append([node, neighbor])

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return _with_self_loops(edge_index, grid_size * grid_size)


def build_radius_edges(grid_size: int = 14, radius: float = 2.9) -> torch.Tensor:
    """
    Build radius graph: connect patches within Euclidean distance <= radius.
    Explicit self-loops are added after radius edges.

    Patch coordinates are their (row, col) positions on the grid.

    Args:
        grid_size: size of the patch grid (e.g., 14)
        radius: distance threshold r_th

    Returns:
        edge_index: [2, num_edges] LongTensor
    """
    coords = []
    for r in range(grid_size):
        for c in range(grid_size):
            coords.append((r, c))

    edges = []
    n = grid_size * grid_size
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ri, ci = coords[i]
            rj, cj = coords[j]
            dist = ((ri - rj) ** 2 + (ci - cj) ** 2) ** 0.5
            if dist <= radius:
                edges.append([i, j])

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return _with_self_loops(edge_index, n)


def build_full_edges(grid_size: int = 14) -> torch.Tensor:
    """
    Build fully connected graph (all patches connected to all others).

    Warning: O(N^2) edges. For grid_size=14, this is 196*196 = 38416 edges
    after self-loops are added.

    Returns:
        edge_index: [2, num_edges] LongTensor
    """
    n = grid_size * grid_size
    src = []
    dst = []
    for i in range(n):
        for j in range(n):
            src.append(i)
            dst.append(j)

    edge_index = torch.stack([
        torch.tensor(src, dtype=torch.long),
        torch.tensor(dst, dtype=torch.long)
    ], dim=0)
    return edge_index


def get_patch_coordinates(grid_size: int = 14) -> torch.Tensor:
    """
    Return (row, col) coordinates for each patch in the grid.

    Returns:
        coords: [N, 2] FloatTensor where N = grid_size^2
    """
    coords = []
    for r in range(grid_size):
        for c in range(grid_size):
            coords.append([float(r), float(c)])
    return torch.tensor(coords)


class GraphBuilder:
    """
    Pre-computes and caches graph structure for a given configuration.

    The edge_index is the same for all images (since ViT uses fixed patch grid),
    so we compute it once and reuse.
    """

    def __init__(
        self,
        graph_type: Literal["spatial", "radius", "full"] = "full",
        grid_size: int = 14,
        radius: float = 2.9,
    ):
        self.graph_type = graph_type
        self.grid_size = grid_size
        self.radius = radius

        # Pre-compute edge_index (CPU, will be moved to device when needed)
        if graph_type == "spatial":
            self._edge_index = build_spatial_edges(grid_size)
        elif graph_type == "radius":
            self._edge_index = build_radius_edges(grid_size, radius)
        elif graph_type == "full":
            self._edge_index = build_full_edges(grid_size)
        else:
            raise ValueError(f"Unknown graph_type: {graph_type}")

        self._coords = get_patch_coordinates(grid_size)

        # Per-device cache: the graph is constant, so transfer it to each
        # device once instead of copying host->device on every forward.
        self._edge_index_cache = {}

        print(f"[GraphBuilder] type={graph_type}, grid={grid_size}x{grid_size}, "
              f"nodes={grid_size**2}, edges={self._edge_index.shape[1]}")

    def get_edge_index(self, device: torch.device) -> torch.Tensor:
        """Return edge_index on the specified device (cached per device)."""
        key = str(device)
        cached = self._edge_index_cache.get(key)
        if cached is None:
            cached = self._edge_index.to(device)
            self._edge_index_cache[key] = cached
        return cached

    def get_coords(self, device: torch.device) -> torch.Tensor:
        """Return patch coordinates on the specified device."""
        return self._coords.to(device)

    @property
    def num_edges(self) -> int:
        return self._edge_index.shape[1]

    @property
    def num_nodes(self) -> int:
        return self.grid_size ** 2
