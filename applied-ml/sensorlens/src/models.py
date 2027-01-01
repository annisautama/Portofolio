"""Representation models with one interface: ``fit(Z)``, ``transform(Z)``, and, where defined,
``reconstruct(Z)`` / ``reconstruction_error(Z)``. All inputs are already-scaled feature matrices."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from src import config


class PCAReducer:
    name = "PCA"

    def __init__(self, n_components=config.LATENT_DIM, random_state: int = config.RANDOM_STATE):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, Z):
        self.pca_ = PCA(self.n_components, random_state=self.random_state).fit(Z)
        self.n_components_ = self.pca_.n_components_
        return self

    def transform(self, Z):
        return self.pca_.transform(Z)

    def reconstruct(self, Z):
        return self.pca_.inverse_transform(self.pca_.transform(Z))

    def reconstruction_error(self, Z):
        return ((self.reconstruct(Z) - Z) ** 2).mean(axis=1)


class UMAPReducer:
    """UMAP; no inverse map is used, so it has no reconstruction error."""
    name = "UMAP"

    def __init__(self, n_components=config.LATENT_DIM, n_neighbors: int = 30, min_dist: float = 0.0,
                 random_state: int = config.RANDOM_STATE):
        self.n_components, self.n_neighbors, self.min_dist = n_components, n_neighbors, min_dist
        self.random_state = random_state

    def fit(self, Z):
        import umap
        self.umap_ = umap.UMAP(n_components=self.n_components, n_neighbors=self.n_neighbors,
                               min_dist=self.min_dist, random_state=self.random_state).fit(Z)
        self.n_components_ = self.n_components
        return self

    def transform(self, Z):
        return self.umap_.transform(Z)


def _mlp(sizes):
    import torch.nn as nn
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


class AutoencoderReducer:
    """Symmetric MLP autoencoder 128-64-32-16-8-16-32-64-128 (GELU, AdamW, MSE).

    Trained for a fixed number of epochs with a cosine learning-rate decay. Early stopping on a small validation
    split was tried first and stopped too early: with ~1,350 calibration rows the validation loss is dominated by a
    few extreme measurements. An optional ``Z_monitor`` is only recorded for the training curve, never used to choose.
    """
    name = "Autoencoder"

    def __init__(self, n_components=config.LATENT_DIM, hidden=(64, 32, 16), epochs: int = 1500, batch_size: int = 64,
                 lr: float = 2e-3, weight_decay: float = 1e-4, random_state: int = config.RANDOM_STATE):
        self.n_components, self.hidden = n_components, tuple(hidden)
        self.epochs, self.batch_size, self.lr, self.weight_decay = epochs, batch_size, lr, weight_decay
        self.random_state = random_state

    def _build(self, n_in):
        import torch.nn as nn
        enc = _mlp([n_in, *self.hidden, self.n_components])
        dec = _mlp([self.n_components, *self.hidden[::-1], n_in])
        return nn.ModuleDict({"encoder": enc, "decoder": dec})

    def fit(self, Z, Z_monitor=None, log_every: int = 10):
        import torch
        torch.manual_seed(self.random_state)
        Xtr = torch.tensor(np.asarray(Z, dtype=np.float32))
        Xmo = None if Z_monitor is None else torch.tensor(np.asarray(Z_monitor, dtype=np.float32))
        self.net_ = self._build(Xtr.shape[1])
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        g = torch.Generator().manual_seed(self.random_state)
        self.history_ = []
        for epoch in range(self.epochs):
            self.net_.train()
            perm = torch.randperm(len(Xtr), generator=g)
            total = 0.0
            for i in range(0, len(Xtr), self.batch_size):
                xb = Xtr[perm[i:i + self.batch_size]]
                loss = ((self.net_["decoder"](self.net_["encoder"](xb)) - xb) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item() * len(xb)
            sched.step()
            if epoch % log_every == 0 or epoch == self.epochs - 1:
                mon = np.nan
                if Xmo is not None:
                    self.net_.eval()
                    with torch.no_grad():
                        mon = ((self.net_["decoder"](self.net_["encoder"](Xmo)) - Xmo) ** 2).mean().item()
                self.history_.append((epoch, total / len(Xtr), mon))
        self.net_.eval()
        self.train_mse_ = float(self.reconstruction_error(Z).mean())
        self.n_components_ = self.n_components
        return self

    def _run(self, Z, part):
        import torch
        self.net_.eval()
        with torch.no_grad():
            x = torch.tensor(np.asarray(Z, dtype=np.float32))
            z = self.net_["encoder"](x)
            return (z if part == "encode" else self.net_["decoder"](z)).numpy()

    def transform(self, Z):
        return self._run(Z, "encode")

    def reconstruct(self, Z):
        return self._run(Z, "decode")

    def reconstruction_error(self, Z):
        return ((self.reconstruct(Z) - np.asarray(Z, dtype=np.float32)) ** 2).mean(axis=1)

    def save(self, path: Path):
        import torch
        torch.save({"params": {k: getattr(self, k) for k in ("n_components", "hidden")},
                    "n_in": self.net_["encoder"][0].in_features, "state": self.net_.state_dict()}, path)

    @classmethod
    def load(cls, path: Path):
        import torch
        blob = torch.load(path, weights_only=False)
        m = cls(**blob["params"])
        m.net_ = m._build(blob["n_in"]); m.net_.load_state_dict(blob["state"]); m.n_components_ = m.n_components
        return m


REDUCERS = {"PCA": PCAReducer, "UMAP": UMAPReducer, "Autoencoder": AutoencoderReducer}


def make_reducer(name: str, n_components=config.LATENT_DIM, **kw):
    return REDUCERS[name](n_components=n_components, **kw)
