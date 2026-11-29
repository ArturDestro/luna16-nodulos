import numpy as np
import pandas as pd
import os
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from typing import List


def aumentar_cubo(cubo, rng, rotacoes=True, max_desloc=3):
    """Augmentation no cubo inteiro, ANTES de cortar"""
    if rotacoes:
        cubo = np.transpose(cubo, rng.permutation(3))
    for eixo in range(3):
        if rng.random() < 0.5:
            cubo = np.roll(np.flip(cubo, axis=eixo), 1, axis=eixo)
    if max_desloc:
        d = rng.integers(-max_desloc, max_desloc + 1, size=3)
        p = max_desloc
        grande = np.pad(cubo, p, mode="edge")
        n = cubo.shape
        cubo = grande[p + d[0]:p + d[0] + n[0], p + d[1]:p + d[1] + n[1], p + d[2]:p + d[2] + n[2]]
    return np.ascontiguousarray(cubo)


def cortar(cubo, cortes="axiais"):
    """Os 3 canais que entram na ResNet"""
    c = cubo.shape[0] // 2
    if cortes == "axiais":
        return cubo[c - 1:c + 2, :, :]
    if cortes == "ortogonais":
        return np.stack([cubo[c, :, :], cubo[:, c, :], cubo[:, :, c]])
    raise ValueError(f"cortes desconhecido: {cortes}")


class LunaPatchDataset(Dataset):
    MEAN = 0.281543
    STD = 0.272022

    def __init__(self, train_manifest, patches_path='data/patches', augment=False,
                 modo_aug="flip", cortes="axiais", max_desloc=3):
        self.train = train_manifest
        self.patches_path = patches_path
        self.augment = augment
        self.modo_aug = modo_aug
        self.cortes = cortes
        self.max_desloc = max_desloc
        if modo_aug not in ("flip", "3d"):
            raise ValueError(f"modo_aug desconhecido: {modo_aug}")

    def _load_patch(self, patch_name: str):
        path = os.path.join(self.patches_path, patch_name)
        return np.load(path)

    def _slice(self, array: np.array):
        return cortar(array, self.cortes)

    def _normalize(self, array: np.array):
        array = np.clip(array, -1000, 400)
        array = (array + 1000) / 1400
        array = (array - self.MEAN) / self.STD
        return array

    def _augment(self, norm_array: np.array):
        """Caminho original: espelha os 3 cortes axiais já normalizados"""
        for axis in range(3):
            if np.random.rand() < 0.5:
                norm_array = np.flip(norm_array, axis=axis)
        return np.ascontiguousarray(norm_array)

    def __len__(self):
        return len(self.train)

    def __getitem__(self, idx):
        row = self.train.iloc[idx]
        x = self._load_patch(row['patch_file'])
        original = self.modo_aug == "flip" and self.cortes == "axiais"
        if self.augment and not original:
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            x = aumentar_cubo(x, rng, rotacoes=(self.modo_aug == "3d"),
                              max_desloc=self.max_desloc if self.modo_aug == "3d" else 0)
        x = self._slice(x)
        x = self._normalize(x)
        if self.augment and original:
            x = self._augment(x)
        x = torch.from_numpy(np.ascontiguousarray(x)).float()
        y = torch.tensor(int(row['class']), dtype=torch.long)
        return x, y


def load_manifest(path: str):
    manifest_df = pd.read_csv(path)
    columns = ['patch_file', 'seriesuid', 'class', 'subset', 'diameter_mm']
    for column in columns:
        if column not in manifest_df.columns:
            raise ValueError("Necessary columns not found in manifest csv")
    return manifest_df


def split_manifest(manifest: pd.DataFrame, val_subset: List[int]):
    val_manifest = manifest[manifest['subset'].isin(val_subset)]
    train_manifest = manifest[~manifest['subset'].isin(val_subset)]
    return train_manifest, val_manifest


def define_weights(train_manifest: pd.DataFrame):
    length = len(train_manifest)
    n0 = len(train_manifest[train_manifest['class'] == 0]) / length
    n1 = len(train_manifest[train_manifest['class'] == 1]) / length
    weights_dict = {0: n0**(-1), 1: n1**(-1)}
    return train_manifest['class'].map(weights_dict).values


def make_dataloader(train_manifest, val_manifest, patches_path="data/patches",
                    batch_size=64, num_workers=4, amostras_por_epoca=None, seed=42,
                    modo_aug="flip", cortes="axiais", max_desloc=3):
    train_ds = LunaPatchDataset(train_manifest, patches_path, augment=True,
                                modo_aug=modo_aug, cortes=cortes, max_desloc=max_desloc)
    val_ds = LunaPatchDataset(val_manifest, patches_path, augment=False, cortes=cortes)
    weights = define_weights(train_manifest)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(weights.copy(), dtype=torch.double),
        num_samples=amostras_por_epoca or len(weights),
        replacement=True,
        generator=torch.Generator().manual_seed(seed)
    )
    persistentes = num_workers > 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers,
                              persistent_workers=persistentes)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            persistent_workers=persistentes)

    return train_loader, val_loader
