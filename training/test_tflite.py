"""Teste rápido do modelo TFLite exportado.

Uso:
python training/test_tflite.py --model outputs/pet_unet_fp32.tflite --image_size 128

Se nenhuma imagem for informada com --image, o script baixa/usa uma imagem do Oxford-IIIT Pet.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import datasets
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def get_interpreter(model_path: str):
    try:
        import tensorflow as tf

        return tf.lite.Interpreter(model_path=model_path)
    except Exception:
        try:
            from tflite_runtime.interpreter import Interpreter

            return Interpreter(model_path=model_path)
        except Exception as exc:
            raise RuntimeError(
                "Instale `tensorflow` ou `tflite-runtime` para testar o .tflite no Python."
            ) from exc


def preprocess(image: Image.Image, input_shape: list[int], image_size: int) -> np.ndarray:
    image = image.convert("RGB")
    resized = TF.resize(
        image,
        [image_size, image_size],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    tensor = TF.to_tensor(resized)
    tensor = TF.normalize(tensor, MEAN, STD).numpy().astype(np.float32)

    # LiteRT Torch normalmente preserva NCHW: [1, 3, H, W].
    # O código também aceita NHWC: [1, H, W, 3].
    if len(input_shape) == 4 and input_shape[1] == 3:
        return tensor[None, ...]
    if len(input_shape) == 4 and input_shape[-1] == 3:
        return np.transpose(tensor, (1, 2, 0))[None, ...]
    raise ValueError(f"Formato de entrada não suportado: {input_shape}")


def output_to_mask(output: np.ndarray) -> np.ndarray:
    output = np.asarray(output)

    if output.ndim == 4 and output.shape[1] == 2:  # [1, 2, H, W]
        pred = np.argmax(output[0], axis=0)
    elif output.ndim == 4 and output.shape[-1] == 2:  # [1, H, W, 2]
        pred = np.argmax(output[0], axis=-1)
    else:
        raise ValueError(f"Formato de saída não suportado: {output.shape}")

    return pred.astype(np.uint8)


def load_image(args) -> Image.Image:
    if args.image:
        return Image.open(args.image).convert("RGB")

    ds = datasets.OxfordIIITPet(
        root=args.data_dir,
        split="test",
        target_types="segmentation",
        download=True,
    )
    image, _ = ds[0]
    return image.convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--output", type=str, default="tflite_prediction.png")
    args = parser.parse_args()

    interpreter = get_interpreter(args.model)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    input_shape = input_details["shape"].tolist()

    image = load_image(args)
    input_array = preprocess(image, input_shape=input_shape, image_size=args.image_size)

    interpreter.set_tensor(input_details["index"], input_array)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details["index"])
    pred = output_to_mask(output)

    print("Input shape:", input_details["shape"])
    print("Output shape:", output_details["shape"])
    print("Output min:", float(output.min()))
    print("Output max:", float(output.max()))
    print("Output mean:", float(output.mean()))
    print("Classes na máscara:", np.unique(pred, return_counts=True))

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(image)
    axes[0].set_title("Imagem")
    axes[0].axis("off")

    axes[1].imshow(image.resize((pred.shape[1], pred.shape[0])))
    axes[1].imshow(pred, cmap="Reds", alpha=0.45, vmin=0, vmax=1)
    axes[1].set_title("TFLite: máscara sobreposta")
    axes[1].axis("off")

    output_path = Path(args.output)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f"Visualização salva em: {output_path.resolve()}")


if __name__ == "__main__":
    main()
