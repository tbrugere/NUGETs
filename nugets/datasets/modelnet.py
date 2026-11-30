from typing import Literal
from pathlib import Path
from torch import Tensor
import torch
import numpy as np
from collections import defaultdict

from torch_geometric.datasets import ModelNet as Pyg_ModelNet
from torch_geometric.transforms import SamplePoints, BaseTransform
from ml_lib.datasets import Dataset
from ml_lib.datasets.splitting import SplitTransform

from nugets.datasets.datapoint_types import Graph_datapoint, Set_datapoint
from nugets.datasets.register import register


@register
class ModelNet(Dataset[Graph_datapoint]):
    """ModelNet coordinates with a directed nearest-neighbor graph.

    Each point receives edges from its ``n_neighbors`` nearest other points.
    Small samples use all available neighbors; self-loops are excluded.
    """
    datatype = Graph_datapoint

    inner: Pyg_ModelNet|SplitTransform

    def __init__(self, name: Literal["10", "40"]= "10", split_seed = 42,
                 which="train", n_neighbors: int = 16):
        if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, int):
            raise ValueError("n_neighbors must be a positive integer")
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be a positive integer")
        self.n_neighbors = n_neighbors

        root_dir = Path("workdir/datasets/raw")
        root_dir.mkdir(exist_ok=True, parents=True)
        is_train_or_val = which in ("train", "val")
        inner: Pyg_ModelNet|SplitTransform = Pyg_ModelNet(root=str(root_dir), 
                             train=is_train_or_val, 
                             name= name)
        if is_train_or_val:
            split_transform: SplitTransform = SplitTransform(
                    which=which, seed=split_seed, 
                splits=["train", "val"], percents=[.9, .1])
            inner = split_transform(inner)

        self.inner = inner

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, i):
        from sklearn.neighbors import NearestNeighbors

        dp = self.inner[i]
        pointset = dp.pos if dp.pos is not None else dp.x
        if pointset is None:
            raise ValueError("ModelNet samples must provide coordinates or features")
        n_points = pointset.shape[0]
        k = min(self.n_neighbors, n_points - 1)
        if k < 1:
            edges = torch.empty((2, 0), dtype=torch.long, device=pointset.device)
        else:
            search = NearestNeighbors(n_neighbors=k)
            search.fit(pointset.detach().cpu().numpy())
            # With no query argument, kneighbors excludes each point itself.
            neighbors = search.kneighbors(return_distance=False)
            sources = torch.as_tensor(
                neighbors, dtype=torch.long, device=pointset.device).reshape(-1)
            targets = torch.arange(n_points, device=pointset.device)
            edges = torch.stack((sources, targets.repeat_interleave(k)))
        return Graph_datapoint(pointset=pointset, edges=edges)

    def dataset_parameters(self):
        """Report the coordinate dimension used by task encoders."""
        return {"dim": 3}

@register
class ModelNetPointset(Dataset[Set_datapoint]):
    datatype = Set_datapoint
    seed: int = 42
    
    def __init__(self, name: Literal["10", "40"], 
                 split_seed=42, size=1024, length=None, which='train'):
        root_dir=Path('workdir/datasets/raw')
        root_dir.mkdir(exist_ok=True, parents=True)
        is_train_or_val = which in ("train", "val")

        rng = np.random.default_rng(seed=42)

        samples_per_class = length//int(name) if length is not None else None
        self.length = length 
        if which in ('val', 'ood'):
            is_train = False
        else:
            is_train = True
        inner: Pyg_ModelNet|SplitTransform = Pyg_ModelNet(root=str(root_dir), 
                             train=is_train, 
                             name=name, transform=SamplePoints(num=size))
        if length is not None: 
            if is_train:
                class_to_indices = defaultdict(list)
                for i in range(len(inner)):
                    y = int(inner[i].y.item())
                    class_to_indices[y].append(i)
                selected_indices = []
                for y in class_to_indices:
                    idxs = class_to_indices[y]
                    sampled_idxs = rng.choice(idxs, size=samples_per_class, replace=False)
                    selected_indices.extend(sampled_idxs)
            else:
                num_selected = length//10
                selected_indices = rng.choice(len(inner), size=num_selected, replace=False)
        
            # Normalize
            selected_pts = inner[selected_indices]
        else:
            selected_pts = inner
        self.inner = []
        for ptset in selected_pts:
            centered = ptset.pos - ptset.pos.mean(dim=0, keepdim=True)
            scale = torch.linalg.norm(centered, dim=1).max()
            if scale > 0:
                centered = centered / scale
            self.inner.append(centered)
        self.size=size
        if self.length is None:
            self.length = len(self.inner)
        
    def __len__(self):
        return len(self.inner)

    def __getitem__(self, i):
        dp = self.inner[i]
        return Set_datapoint(pointset=dp)
    
    def dataset_parameters(self):
        return {'dim': 3, 'size': self.size, 'length': self.length}
