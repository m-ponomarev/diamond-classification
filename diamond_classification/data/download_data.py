import csv
import random
import shutil
from pathlib import Path

import hydra
import kagglehub
from omegaconf import DictConfig


def train_val_test_split(
    data_dir: str | Path,
    val_split: float,
    test_split: float,
    seed: int = 42,
) -> None:
    data_dir = Path(data_dir)

    source_csv = data_dir / "diamond_data.csv"

    with source_csv.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)
        fieldnames = reader.fieldnames

    random.seed(seed)
    random.shuffle(rows)

    val_size = int(len(rows) * val_split)
    test_size = int(len(rows) * test_split)
    val_rows = rows[:val_size]
    test_rows = rows[val_size : val_size + test_size]
    train_rows = rows[val_size + test_size :]

    train_csv = data_dir / "diamond_data_train.csv"
    val_csv = data_dir / "diamond_data_val.csv"
    test_csv = data_dir / "diamond_data_test.csv"

    with val_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(val_rows)

    with train_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(train_rows)

    with test_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(test_rows)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def download_data(config: DictConfig) -> None:
    kaggle_path = config.data.kaggle_path
    data_dir = Path(config.data.data_dir)

    path = kagglehub.dataset_download(kaggle_path)
    data_path = Path(path) / "web_scraped"

    shutil.copytree(data_path, data_dir, dirs_exist_ok=True)
    shutil.rmtree(path)

    train_val_test_split(
        data_dir=data_dir,
        val_split=config.data.val_split,
        test_split=config.data.test_split,
        seed=23,
    )


if __name__ == "__main__":
    # fire.Fire(download_data)
    download_data()
