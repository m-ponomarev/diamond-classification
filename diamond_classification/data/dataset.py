import csv
from pathlib import Path
from typing import Callable, Optional

import pytorch_lightning as pl
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class DiamondDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        transform: Optional[Callable] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.transform = transform

        csv_path = self.data_dir / f"diamond_data_{split}.csv"

        self.images = []
        self.labels = []
        self.categories = []

        self.classes = [
            "cushion",
            "emerald",
            "heart",
            "marquise",
            "oval",
            "pear",
            "princess",
            "round",
        ]
        self.class_to_label = {
            class_name: index for index, class_name in enumerate(sorted(self.classes))
        }

        with csv_path.open(newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            rows = list(reader)

        for row in rows:
            if row["path_to_img"] == "web_scraped/emerald/220188-630.jpg":
                continue
            image_path = self.data_dir / row["path_to_img"].replace("web_scraped/", "")
            self.images.append(image_path)
            self.labels.append(self.class_to_label[row["shape"]])
            self.categories.append(row["shape"])

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image_path = self.images[index]
        label = self.labels[index]
        category = self.categories[index]

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label, category


class DiamondsDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_dir: str | Path,
        batch_size: int,
        num_workers: int,
        image_size: int = 224,
        transform_mean: list = [0.485, 0.456, 0.406],
        transform_std: list = [0.229, 0.224, 0.225],
    ) -> None:
        super().__init__()

        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.transform_mean = transform_mean
        self.transform_std = transform_std

        self.train_dataset: Optional[DiamondDataset] = None
        self.val_dataset: Optional[DiamondDataset] = None
        self.test_dataset: Optional[DiamondDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        train_transforms = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.transform_mean, std=self.transform_std),
            ]
        )

        val_transforms = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.transform_mean, std=self.transform_std),
            ]
        )

        self.train_dataset = DiamondDataset(
            data_dir=self.data_dir,
            split="train",
            transform=train_transforms,
        )

        self.val_dataset = DiamondDataset(
            data_dir=self.data_dir,
            split="val",
            transform=val_transforms,
        )

        self.test_dataset = DiamondDataset(
            data_dir=self.data_dir,
            split="test",
            transform=val_transforms,
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
