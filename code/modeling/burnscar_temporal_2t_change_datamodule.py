# -*- coding: utf-8 -*-

import lightning as L
from torch.utils.data import DataLoader

from burnscar_temporal_2t_change_dataset import BurnScarTemporal2TChangeDataset


class BurnScarTemporal2TChangeDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_dir,
        train_txt,
        val_txt,
        test_txt,
        batch_size=1,
        num_workers=4,
        change_features=None,
        train_augment=False,
        context_frame="t_minus",
        change_direction="context_to_target",
        image_frame_order=None,
        use_tl_metadata=False,
        tl_context_months=1,
        tl_metadata_csv=None,
        tl_metadata_mode="all",
        tl_frame_order=None,
        normalize_images=True,
        mask_size=512,
        mask_invalid_change=True,
    ):
        super().__init__()

        self.data_dir = data_dir
        self.train_txt = train_txt
        self.val_txt = val_txt
        self.test_txt = test_txt
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.change_features = change_features
        self.train_augment = train_augment
        self.context_frame = context_frame
        self.change_direction = change_direction
        self.image_frame_order = image_frame_order
        self.use_tl_metadata = use_tl_metadata
        self.tl_context_months = tl_context_months
        self.tl_metadata_csv = tl_metadata_csv
        self.tl_metadata_mode = tl_metadata_mode
        self.tl_frame_order = tl_frame_order
        self.normalize_images = normalize_images
        self.mask_size = mask_size
        self.mask_invalid_change = mask_invalid_change
        # TerraTorch's test-time sample plotting dereferences ``val_dataset``
        # even when setup("test") was called directly.  Keep the attribute
        # defined so checkpoint evaluation cannot fail after training finishes.
        self.val_dataset = None

    def setup(self, stage=None):
        dataset_kwargs = {
            "change_features": self.change_features,
            "context_frame": self.context_frame,
            "change_direction": self.change_direction,
            "image_frame_order": self.image_frame_order,
            "use_tl_metadata": self.use_tl_metadata,
            "tl_context_months": self.tl_context_months,
            "tl_metadata_csv": self.tl_metadata_csv,
            "tl_metadata_mode": self.tl_metadata_mode,
            "tl_frame_order": self.tl_frame_order,
            "normalize_images": self.normalize_images,
            "mask_size": self.mask_size,
            "mask_invalid_change": self.mask_invalid_change,
        }
        if stage in (None, "fit"):
            self.train_dataset = BurnScarTemporal2TChangeDataset(
                self.data_dir,
                self.train_txt,
                augment=self.train_augment,
                **dataset_kwargs,
            )
            self.val_dataset = BurnScarTemporal2TChangeDataset(self.data_dir, self.val_txt, **dataset_kwargs)
        elif stage == "validate":
            self.val_dataset = BurnScarTemporal2TChangeDataset(
                self.data_dir, self.val_txt, **dataset_kwargs
            )
        if stage in (None, "test", "predict"):
            self.test_dataset = BurnScarTemporal2TChangeDataset(
                self.data_dir, self.test_txt, **dataset_kwargs
            )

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
