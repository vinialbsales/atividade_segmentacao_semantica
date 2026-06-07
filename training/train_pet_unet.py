"""
Treinamento de segmentação semântica binária com U-Net no Oxford-IIIT Pet.

Classes usadas:
    0 -> background
    1 -> pet, incluindo borda/contorno do trimap

Exemplo:
python training/train_pet_unet.py \
  --data_dir ./data \
  --output_dir ./outputs \
  --epochs 10 \
  --image_size 128 \
  --train_subset 800 \
  --val_subset 200 \
  --test_subset 200 \
  --export_tflite
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchmetrics.classification import MulticlassAccuracy, MulticlassJaccardIndex
from torchvision import datasets
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF
from tqdm import tqdm


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@dataclass
class TrainConfig:
    data_dir: str
    output_dir: str
    image_size: int = 128
    epochs: int = 10
    batch_size: int = 16
    lr: float = 1e-3
    train_subset: int = 800
    val_subset: int = 200
    test_subset: int = 200
    num_workers: int = 2
    seed: int = 42
    export_tflite: bool = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class OxfordPetBinarySegmentation(Dataset):
    """Dataset Oxford-IIIT Pet com máscara binária.

    O target original é um trimap com valores:
        1: pet
        2: background
        3: border/contorno

    Para simplificar a atividade, usamos:
        0: background, quando trimap == 2
        1: pet, quando trimap == 1 ou trimap == 3
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        image_size: int,
        download: bool = True,
        augment: bool = False,
    ) -> None:
        self.dataset = datasets.OxfordIIITPet(
            root=str(root),
            split=split,
            target_types="segmentation",
            download=download,
        )
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self.dataset[idx]

        image = image.convert("RGB")
        mask = mask.convert("L")

        if self.augment and random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        image = TF.resize(
            image,
            [self.image_size, self.image_size],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        mask = TF.resize(
            mask,
            [self.image_size, self.image_size],
            interpolation=InterpolationMode.NEAREST,
        )

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, MEAN, STD)

        mask_np = np.array(mask, dtype=np.uint8)
        binary_mask = np.where(mask_np == 2, 0, 1).astype(np.int64)
        mask_tensor = torch.from_numpy(binary_mask)

        return image_tensor, mask_tensor


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetSmall(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 2, features: tuple[int, ...] = (32, 64, 128, 256)) -> None:
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        current_channels = in_channels
        for feature in features:
            self.downs.append(DoubleConv(current_channels, feature))
            current_channels = feature

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        current_channels = features[-1] * 2
        for feature in reversed(features):
            self.ups.append(nn.ConvTranspose2d(current_channels, feature, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feature * 2, feature))
            current_channels = feature

        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip_connections: list[torch.Tensor] = []

        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip = skip_connections[idx // 2]
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat((skip, x), dim=1)
            x = self.ups[idx + 1](x)

        return self.final_conv(x)


def make_subset(dataset: Dataset, size: int, seed: int) -> Dataset:
    if size <= 0 or size >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:size].tolist()
    return Subset(dataset, indices)


def build_dataloaders(cfg: TrainConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    # Duas instâncias do mesmo split: treino com augmentação e validação sem augmentação.
    full_train_aug = OxfordPetBinarySegmentation(cfg.data_dir, split="trainval", image_size=cfg.image_size, augment=True)
    full_train_noaug = OxfordPetBinarySegmentation(cfg.data_dir, split="trainval", image_size=cfg.image_size, augment=False)
    test_ds = OxfordPetBinarySegmentation(cfg.data_dir, split="test", image_size=cfg.image_size, augment=False)

    requested = min(len(full_train_aug), cfg.train_subset + cfg.val_subset)
    train_size = min(cfg.train_subset, requested)
    val_size = min(cfg.val_subset, requested - train_size)

    if val_size <= 0:
        raise ValueError("val_subset precisa ser maior que zero e menor que o subconjunto trainval.")

    generator = torch.Generator().manual_seed(cfg.seed)
    selected_indices = torch.randperm(len(full_train_aug), generator=generator)[:requested].tolist()
    train_indices = selected_indices[:train_size]
    val_indices = selected_indices[train_size:train_size + val_size]

    train_ds = Subset(full_train_aug, train_indices)
    val_ds = Subset(full_train_noaug, val_indices)
    test_ds = make_subset(test_ds, cfg.test_subset, cfg.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0

    for images, masks in tqdm(loader, desc="Treino", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict[str, float]:
    model.eval()
    running_loss = 0.0

    iou_metric = MulticlassJaccardIndex(num_classes=2, average="macro").to(device)
    acc_metric = MulticlassAccuracy(num_classes=2, average="micro").to(device)

    for images, masks in tqdm(loader, desc="Avaliação", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)
        preds = torch.argmax(logits, dim=1)

        running_loss += loss.item() * images.size(0)
        iou_metric.update(preds, masks)
        acc_metric.update(preds, masks)

    return {
        "loss": running_loss / len(loader.dataset),
        "iou": float(iou_metric.compute().detach().cpu()),
        "accuracy": float(acc_metric.compute().detach().cpu()),
    }


def denormalize(image: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MEAN, device=image.device).view(3, 1, 1)
    std = torch.tensor(STD, device=image.device).view(3, 1, 1)
    return torch.clamp(image * std + mean, 0, 1)


@torch.no_grad()
def save_visualization(model: nn.Module, loader: DataLoader, device: torch.device, output_path: Path) -> None:
    model.eval()
    images, masks = next(iter(loader))
    images = images.to(device)
    logits = model(images)
    preds = torch.argmax(logits, dim=1).cpu()

    n = min(4, images.size(0))
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n):
        img = denormalize(images[i].cpu()).permute(1, 2, 0).numpy()
        gt = masks[i].numpy()
        pred = preds[i].numpy()

        axes[i, 0].imshow(img)
        axes[i, 0].set_title("Imagem")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title("Máscara real")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(img)
        axes[i, 2].imshow(pred, cmap="Reds", alpha=0.45, vmin=0, vmax=1)
        axes[i, 2].set_title("Predição")
        axes[i, 2].axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def export_tflite(model: nn.Module, checkpoint_path: Path, output_path: Path, image_size: int, device: torch.device) -> None:
    """Exporta o modelo PyTorch para TFLite FP32 usando LiteRT Torch.

    O modelo exportado mantém entrada channel-first: [1, 3, H, W].
    O app Android já trata esse formato.
    """
    try:
        import litert_torch
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Não foi possível importar litert_torch. Instale com `pip install litert-torch-nightly` "
            "ou `pip install litert-torch`."
        ) from exc

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval().to(device)

    sample_inputs = (torch.randn(1, 3, image_size, image_size, device=device),)

    print("Convertendo PyTorch -> TFLite FP32 com LiteRT Torch...")
    edge_model = litert_torch.convert(model, sample_inputs)
    edge_model.export(str(output_path))
    print(f"Modelo TFLite salvo em: {output_path}")


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Treina U-Net no Oxford-IIIT Pet e exporta para TFLite.")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train_subset", type=int, default=800)
    parser.add_argument("--val_subset", type=int, default=200)
    parser.add_argument("--test_subset", type=int, default=200)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export_tflite", action="store_true")
    return TrainConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    train_loader, val_loader, test_loader = build_dataloaders(cfg)

    model = UNetSmall(in_channels=3, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    best_iou = -1.0
    best_path = output_dir / "best_pet_unet.pt"
    history: list[dict[str, float]] = []

    start_time = time.time()
    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_iou": val_metrics["iou"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(row)

        print(
            f"Época {epoch:02d}/{cfg.epochs} | "
            f"loss treino={train_loss:.4f} | "
            f"loss val={val_metrics['loss']:.4f} | "
            f"IoU val={val_metrics['iou']:.4f} | "
            f"Acc val={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["iou"] > best_iou:
            best_iou = val_metrics["iou"]
            torch.save(model.state_dict(), best_path)
            save_visualization(model, val_loader, device, output_dir / f"visualization_epoch_{epoch:02d}.png")

    total_time = time.time() - start_time
    model.load_state_dict(torch.load(best_path, map_location=device))
    test_metrics = evaluate(model, test_loader, criterion, device)
    save_visualization(model, test_loader, device, output_dir / "visualization_test.png")

    results = {
        "best_val_iou": best_iou,
        "test_loss": test_metrics["loss"],
        "test_iou": test_metrics["iou"],
        "test_accuracy": test_metrics["accuracy"],
        "total_train_seconds": total_time,
        "history": history,
    }

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\nMétricas finais:")
    print(json.dumps(results, indent=2, ensure_ascii=False))

    if cfg.export_tflite:
        export_tflite(
            model=model,
            checkpoint_path=best_path,
            output_path=output_dir / "pet_unet_fp32.tflite",
            image_size=cfg.image_size,
            device=device,
        )


if __name__ == "__main__":
    main()
