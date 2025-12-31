from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
from data.dataset import DiamondsDataModule
from model.cnn import CNNClassifier
from model.vit import ViTClassifier
from omegaconf import DictConfig
from pytorch_lightning.loggers import MLFlowLogger


def set_seed(seed: int) -> None:
    pl.seed_everything(seed, workers=True)
    torch.use_deterministic_algorithms(False)


def build_model(config: DictConfig):
    if config.model.name == "cnn":
        return CNNClassifier(
            num_classes=config.model.num_classes,
            lr=config.model.lr,
        )

    if config.model.name == "vit":
        return ViTClassifier(
            model_name=config.model.pretrained_model,
            num_classes=config.model.num_classes,
            lr=config.model.lr,
            weight_decay=config.model.weight_decay,
        )


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def train(config: DictConfig) -> None:
    set_seed(config.train.seed)

    logger = MLFlowLogger(
        tracking_uri=config.logger.tracking_uri,
        experiment_name=config.logger.experiment_name,
    )

    logger.log_hyperparams(config)

    data_module = DiamondsDataModule(
        data_dir=config.data.data_dir,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        image_size=config.data.image_size,
        transform_mean=config.data.mean,
        transform_std=config.data.std,
    )

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        monitor="val/loss",
        dirpath=config.model.model_path,
        filename="model_{val_loss:.2f}",
        save_top_k=1,
        mode="min",
    )

    model = build_model(config)

    trainer = pl.Trainer(
        max_epochs=config.train.epochs,
        accelerator="auto",
        devices="auto",
        logger=logger,
        deterministic=False,
        callbacks=[checkpoint_callback],
    )

    trainer.fit(model, datamodule=data_module)

    Path(config.model.model_path).mkdir(exist_ok=True)

    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sample_input = torch.randn(1, 3, config.data.image_size, config.data.image_size).to(device)

    onnx_path = Path(config.model.model_path) / config.model.model_onnx_name
    torch.onnx.export(
        model.to(device),
        sample_input,
        onnx_path,
        input_names=["images"],
        output_names=["classes"],
    )


if __name__ == "__main__":
    train()
