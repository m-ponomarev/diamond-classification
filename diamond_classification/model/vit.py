from typing import Any, Dict, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score
from transformers import ViTForImageClassification


class ViTClassifier(pl.LightningModule):
    def __init__(
        self,
        model_name: str = "google/vit-base-patch16-224",
        num_classes: int = 8,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.lr = lr
        self.weight_decay = weight_decay
        self.num_classes = num_classes

        self.model = ViTForImageClassification.from_pretrained(
            model_name, num_labels=num_classes, ignore_mismatched_sizes=True
        )

        self.criterion = nn.CrossEntropyLoss()

        self.train_acc = MulticlassAccuracy(num_classes=num_classes)
        self.val_acc = MulticlassAccuracy(num_classes=num_classes)
        self.train_f1 = MulticlassF1Score(num_classes=num_classes, average="macro")
        self.val_f1 = MulticlassF1Score(num_classes=num_classes, average="macro")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.model(pixel_values=x)
        return outputs.logits

    def _shared_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor],
        step_type: str,
    ) -> torch.Tensor:
        images, targets, _ = batch

        logits = self(images)
        loss = self.criterion(logits, targets)

        preds = torch.argmax(logits, dim=1)

        if step_type == "train":
            acc = self.train_acc(preds, targets)
            f1 = self.train_f1(preds, targets)
        else:
            acc = self.val_acc(preds, targets)
            f1 = self.val_f1(preds, targets)

        self.log(f"{step_type}/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log(f"{step_type}/acc", acc, on_step=True, on_epoch=True, prog_bar=True)
        self.log(f"{step_type}/f1", f1, on_step=False, on_epoch=True)

        return loss

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return self._shared_step(batch, step_type="train")

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return self._shared_step(batch, step_type="val")

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        return optimizer
