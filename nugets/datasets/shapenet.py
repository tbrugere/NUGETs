from typing import Literal
from pathlib import Path
import torch

from torch_geometric.datasets import ShapeNet as Pyg_ShapeNet
from ml_lib.datasets import Dataset
from ml_lib.datasets.splitting import SplitTransform

from nugets.datasets.datapoint_types import Set_datapoint
from nugets.datasets.register import register as dataset_register


@dataset_register
class ShapeNet(Dataset[Set_datapoint]):

    datatype = Set_datapoint

    inner: Pyg_ShapeNet|SplitTransform

    def __init__(self, name: Literal["10", "40"]= "10", split_seed = 42,
                 which="train"):
        root_dir = Path("workdir/datasets/raw")
        root_dir.mkdir(exist_ok=True, parents=True)
        split = "val" if which == "ood" else which
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unsupported ShapeNet split: {which}")
        self.inner = Pyg_ShapeNet(root=str(root_dir), split=split)

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, i):
        dp = self.inner[i]
        pointset = dp.pos
        pointset = pointset - pointset.mean(dim=0, keepdim=True)
        scale = torch.linalg.vector_norm(pointset, dim=1).max()
        if scale > 0:
            pointset = pointset / scale
        return Set_datapoint(pointset)

    def dataset_parameters(self):
        """Report the dimension of the normalized point coordinates."""
        return {"dim": 3}
