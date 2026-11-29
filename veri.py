import os

import numpy as np
import torch

VERI = os.environ.get("ZATURRE_VERI", "data/pneumoniamnist_224.npz")
ORT, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def oku():
    d = np.load(VERI)
    return {b: (d[b + "_images"], d[b + "_labels"].ravel().astype(np.int64)) for b in ("train", "val", "test")}


class Kume(torch.utils.data.Dataset):
    def __init__(self, x, y, artir=False):
        self.x, self.y, self.artir = x, y, artir
        self.donusum = None
        if artir:
            import torchvision.transforms.v2 as T
            # rontgende yatay cevirme yapmiyorum, kalp sol tarafta kalmali
            self.donusum = T.Compose([
                T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
                T.ColorJitter(brightness=0.2, contrast=0.2),
            ])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        g = torch.from_numpy(self.x[i]).float().div(255)[None].repeat(3, 1, 1)
        if self.donusum is not None:
            g = self.donusum(g)
        g = (g - torch.tensor(ORT, dtype=torch.float32)[:, None, None]) / torch.tensor(STD, dtype=torch.float32)[:, None, None]
        return g, self.y[i]
