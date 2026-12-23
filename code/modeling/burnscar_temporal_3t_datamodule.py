# -*- coding: utf-8 -*-

import lightning as L
from torch.utils.data import DataLoader

from burnscar_temporal_3t_dataset import BurnScarTemporal3TDataset


class BurnScarTemporal3TDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_dir,
        train_txt,
        val_txt,
        test_txt,
        batch_size=1,
        num_workers=4,
        frame_order=None,
        train_augment=False,
        use_tl_metadata=False,
        tl_context_months=1,
        tl_metadata_csv=None,
        tl_metadata_mode="all",
        normalize_images=True,
        mask_size=512,
    ):
        super().__init__()

        self.data_dir = data_dir
        self.train_txt = train_txt
        self.val_txt = val_txt
        self.test_txt = test_txt
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.frame_order = frame_order
        self.train_augment = train_augment
        self.use_tl_metadata = use_tl_metadata
        self.tl_context_months = tl_context_months
        self.tl_metadata_csv = tl_metadata_csv
        self.tl_metadata_mode = tl_metadata_mode
        self.normalize_images = normalize_images
        self.mask_size = mask_size
        self.val_dataset = None

    def setup(self, stage=None):
        dataset_kwargs = {
            "frame_order": self.frame_order,
            "use_tl_metadata": self.use_tl_metadata,
            "tl_context_months": self.tl_context_months,
            "tl_metadata_csv": self.tl_metadata_csv,
            "tl_metadata_mode": self.tl_metadata_mode,
            "normalize_images": self.normalize_images,
            "mask_size": self.mask_size,
        }
        if stage in (None, "fit"):
            self.train_dataset = BurnScarTemporal3TDataset(
                self.data_dir,
                self.train_txt,
                augment=self.train_augment,
                **dataset_kwargs,
            )
            self.val_dataset = BurnScarTemporal3TDataset(self.data_dir, self.val_txt, **dataset_kwargs)
        elif stage == "validate":
            self.val_dataset = BurnScarTemporal3TDataset(self.data_dir, self.val_txt, **dataset_kwargs)
        if stage in (None, "test", "predict"):
            self.test_dataset = BurnScarTemporal3TDataset(self.data_dir, self.test_txt, **dataset_kwargs)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def plot(self, sample, split):
        return None
