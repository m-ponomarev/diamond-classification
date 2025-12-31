from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from fire import Fire
from hydra import compose, initialize
from model.cnn import CNNClassifier
from model.vit import ViTClassifier
from PIL import Image
from torchvision import transforms

CLASS_NAMES = [
    "cushion",
    "emerald",
    "heart",
    "marquise",
    "oval",
    "pear",
    "princess",
    "round",
]


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_image(
    image_path: Path, image_size: int, transform_mean: list, transform_std: list
) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=transform_mean,
                std=transform_std,
            ),
        ]
    )

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    return tensor


def infer_ckpt(
    model_path: Path,
    image_tensor: torch.Tensor,
    model_name: str,
) -> str:
    if model_name == "cnn":
        model = CNNClassifier.load_from_checkpoint(model_path)
    elif model_name == "vit":
        model = ViTClassifier.load_from_checkpoint(model_path)
    else:
        raise ValueError(f"Unknown model type: {model_name}")

    model.eval()
    model.freeze()

    with torch.no_grad():
        logits = model(image_tensor)
        prediction_index = torch.argmax(logits, dim=1).item()

    return CLASS_NAMES[prediction_index]


def infer_onnx(
    model_path: Path,
    image_tensor: torch.Tensor,
) -> str:
    session = ort.InferenceSession(
        model_path.as_posix(),
        providers=["CPUExecutionProvider"],
    )

    inputs = {session.get_inputs()[0].name: image_tensor.numpy()}
    outputs = session.run(None, inputs)
    prediction_index = int(np.argmax(outputs[0], axis=1)[0])

    return CLASS_NAMES[prediction_index]


def infer(model_type: str, model_path: str | Path, image_path: str | Path) -> None:
    with initialize(config_path="../configs", version_base="1.1"):
        config = compose(config_name="config")
        device = get_device()
        model_path = Path(model_path)
        image_path = Path(image_path)

        image_size = config.data.image_size
        transform_mean = config.data.mean
        transform_std = config.data.std

        image_tensor = load_image(
            image_path=image_path,
            image_size=image_size,
            transform_mean=transform_mean,
            transform_std=transform_std,
        ).to(device)

        if model_path.suffix == ".ckpt":
            predicted_class = infer_ckpt(
                model_path=model_path,
                image_tensor=image_tensor,
                model_name=model_type,
            )
        elif model_path.suffix == ".onnx":
            predicted_class = infer_onnx(
                model_path=model_path,
                image_tensor=image_tensor,
            )

        print(f"Shape: {predicted_class}")


if __name__ == "__main__":
    Fire(infer)
