import random

import pandas as pd
from torch.utils.data import Dataset, Sampler


class MedicalDataset(Dataset):
    def __init__(self, path):
        frame = pd.read_csv(path, usecols=["segmented_text", "label"], keep_default_na=False)
        if not frame.label.isin([0, 1]).all() or not frame.segmented_text.str.strip().all():
            raise ValueError("Expected nonempty segmented text and binary labels")
        self.texts = frame.segmented_text.tolist()
        self.labels = frame.label.tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {"segmented_text": self.texts[index], "label": self.labels[index]}


class BalancedBatchSampler(Sampler):
    """Training only. Shuffle without replacement and drop unmatched samples."""

    def __init__(self, labels, batch_size=4, seed=42):
        if batch_size < 4 or batch_size % 2:
            raise ValueError("SupCon requires even batches of at least four")
        self.half = batch_size // 2
        self.seed = seed
        self.epoch = 0
        self.groups = {0: [], 1: []}
        for i, label in enumerate(labels):
            self.groups[int(label)].append(i)
        if not len(self):
            raise ValueError("Insufficient samples per class")

    def __len__(self):
        return min(map(len, self.groups.values())) // self.half

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        groups = [g.copy() for g in self.groups.values()]
        for group in groups:
            rng.shuffle(group)
        for i in range(len(self)):
            batch = [idx for g in groups for idx in g[i*self.half:(i+1)*self.half]]
            rng.shuffle(batch)
            yield batch
