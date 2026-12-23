"""Inference data module for the published BurnScars checkpoint."""

import lightning as L
from torch.utils.data import DataLoader

from published_official_burnscars_dataset import PublishedOfficialBurnScarsDataset


class PublishedOfficialBurnScarsDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_dir,
        train_txt,
        val_txt,
        test_txt,
        batch_size=1,
        num_workers=4,
        mask_size=512,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.train_txt = train_txt
        self.val_txt = val_txt
        self.test_txt = test_txt
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.mask_size = int(mask_size)
        self.val_dataset = None

    def setup(self, stage=None):
        if stage in (None, "fit"):
            self.train_dataset = PublishedOfficialBurnScarsDataset(
                self.data_dir, self.train_txt, self.mask_size
            )
            self.val_dataset = PublishedOfficialBurnScarsDataset(
                self.data_dir, self.val_txt, self.mask_size
            )
        elif stage == "validate":
            self.val_dataset = PublishedOfficialBurnScarsDataset(
                self.data_dir, self.val_txt, self.mask_size
            )
        if stage in (None, "test", "predict"):
            self.test_dataset = PublishedOfficialBurnScarsDataset(
                self.data_dir, self.test_txt, self.mask_size
            )

    def _loader(self, dataset):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self):
        return self._loader(self.train_dataset)

    def val_dataloader(self):
        return self._loader(self.val_dataset)

    def test_dataloader(self):
        return self._loader(self.test_dataset)

    def plot(self, sample, split):
        del sample, split
        return None
