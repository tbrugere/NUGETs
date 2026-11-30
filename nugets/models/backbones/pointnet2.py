"""PointNet backbone for heterogeneous batches of point sets."""

import torch
from torch import Tensor
from torch import nn
from torch_geometric.nn import MessagePassing
from torch_heterogeneous_batching import Batch

from nugets.datasets.datapoint_types import Graph_batch
from nugets.models.backbone import BackBone, int_hyperparameter, model_attribute
from nugets.models.backbones.register import register


class PointNetLayer(MessagePassing):
    """Aggregate neighbor features and relative positions with a max reduction."""

    def __init__(self, in_channels: int, out_channels: int, pos_dim: int):
        super().__init__(aggr='max')

        self.mlp = nn.Sequential(
            nn.Linear(in_channels + pos_dim, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels),
        )

    def forward(self,
        h: Tensor,
        pos: Tensor,
        edge_index: Tensor,
    ) -> Tensor:
        """Propagate features along the neighborhood edges."""
        return self.propagate(edge_index, h=h, pos=pos)

    def message(self,
        h_j: Tensor,
        pos_j: Tensor,
        pos_i: Tensor,
    ) -> Tensor:
        """Embed each neighbor feature together with its relative position."""
        edge_feat = torch.cat([h_j, pos_j - pos_i], dim=-1)
        return self.mlp(edge_feat)


@register
class PointNetPlus(BackBone):
    """PointNet message passing on neighborhoods within each encoded set.

    Encoded point vectors serve as both initial features and positions. Graph
    batches supply their own edges; point-set batches get nearest-neighbor edges.
    Outputs retain the input batch structure for task-specific decoders.
    """

    n_layers: int = int_hyperparameter(description="number of message passing layers")
    d_model: int = int_hyperparameter(
        description="number of dimensions of the input and output")
    feed_forward_hidden_dim: int = int_hyperparameter(
        description="hidden dimension for message MLPs")
    n_neighbors: int = int_hyperparameter(
        default=16, description="maximum number of neighbors, including self")

    layers: nn.ModuleList = model_attribute()
    out_proj: nn.Linear = model_attribute()

    def __setup__(self):
        """Initialize the message passing layers and output projection."""
        for name in ('n_layers', 'd_model', 'feed_forward_hidden_dim', 'n_neighbors'):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")

        self.layers = nn.ModuleList([
            PointNetLayer(
                self.d_model if i == 0 else self.feed_forward_hidden_dim,
                self.feed_forward_hidden_dim,
                self.d_model,
            )
            for i in range(self.n_layers)
        ])
        self.out_proj = nn.Linear(self.feed_forward_hidden_dim, self.d_model)

    @torch.no_grad()
    def _edge_index(self, batch: Batch) -> Tensor:
        # Build each graph separately so messages never cross set boundaries.
        edges = []
        offset = 0
        for points in batch:
            n_points = points.shape[0]
            if n_points:
                k = min(self.n_neighbors, n_points)
                positions = points.detach()
                if positions.dtype in (torch.float16, torch.bfloat16):
                    positions = positions.float()
                distances = torch.cdist(positions, positions)
                # Always include the point itself, even for duplicate positions.
                distances.fill_diagonal_(-1)
                neighbors = distances.topk(k, largest=False, dim=-1).indices
                centers = torch.arange(n_points, device=points.device)
                centers = centers.repeat_interleave(k)
                edges.append(torch.stack((neighbors.reshape(-1), centers)) + offset)
            offset += n_points
        if not edges:
            return torch.empty((2, 0), dtype=torch.long, device=batch.data.device)
        return torch.cat(edges, dim=1)

    def forward(self, batch: Batch | Graph_batch, return_reg_loss: bool = False):
        """Return per-point embeddings and no regularization loss."""
        del return_reg_loss
        edge_index = None
        if isinstance(batch, Graph_batch):
            edge_index = batch.edges
            batch = batch.pointset
        if batch.order != 1:
            raise ValueError("PointNet expects a batch of point sets (order=1)")

        pos = batch.data
        if edge_index is None:
            edge_index = self._edge_index(batch)
        h = pos
        for layer in self.layers:
            h = layer(h=h, pos=pos, edge_index=edge_index).relu()
        return batch.batch_like(self.out_proj(h)), None

    def get_input_dim(self):
        """Return the encoded input dimension."""
        return self.d_model

    def get_output_dim(self):
        """Return the per-point output dimension."""
        return self.d_model

