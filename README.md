# Segmentação Semântica com U-Net e TensorFlow Lite

Este repositório contém a implementação da atividade de Segmentação Semântica. O objetivo foi treinar um modelo de segmentação, converter o modelo para TensorFlow Lite e executar a inferência em um aplicativo Android.

O modelo foi treinado usando o dataset Oxford-IIIT Pet, que contém imagens de gatos e cachorros com máscaras de segmentação. No app Android, a máscara prevista é exibida sobre a imagem original.

## Ambiente utilizado

O treinamento foi executado no Arch Linux com:

- Python 3.10 em ambiente Conda
- PyTorch com CUDA 12.8
- GPU NVIDIA RTX 5060
- Android Studio
- Emulador Pixel 6 API 35

## Treinamento

O modelo usado foi uma U-Net pequena, com entrada de 128x128 pixels. Para reduzir o tempo de treinamento, foi utilizado um subset do Oxford-IIIT Pet.

Comando usado no treinamento:

```bash
python training/train_pet_unet.py \
  --data_dir ./data \
  --output_dir ./outputs \
  --image_size 128 \
  --epochs 10 \
  --batch_size 16 \
  --train_subset 800 \
  --val_subset 200 \
  --test_subset 200 \
  --export_tflite
```

## Métricas obtidas

As métricas finais obtidas foram:

- Melhor IoU de validação: aproximadamente 0.764
- IoU no teste: aproximadamente 0.775
- Acurácia no teste: aproximadamente 0.878

Os resultados completos estão em:

```text
outputs/metrics.json
```

## Conversão para TensorFlow Lite

O modelo foi exportado para TensorFlow Lite em FP32.

Durante os testes, a primeira exportação gerou saídas inválidas com `NaN`. Para resolver isso, o modelo foi reexportado usando CPU. Depois da nova exportação, o teste com `training/test_tflite.py` confirmou que a saída do modelo continha as duas classes esperadas: fundo e pet.

O modelo final usado pelo app está em:

```text
android/app/src/main/assets/pet_unet_fp32.tflite
```

## Aplicativo Android

O app Android foi implementado em Kotlin. Ele permite:

- selecionar uma imagem do dispositivo;
- executar a inferência usando TensorFlow Lite;
- exibir a máscara segmentada sobreposta à imagem original.

O teste foi feito no emulador do Android Studio. A região segmentada aparece em verde sobre a imagem original.

## Estrutura do projeto

```text
.
├── android/
│   ├── README_ANDROID.md
│   └── app/src/main/assets/pet_unet_fp32.tflite
├── training/
│   ├── train_pet_unet.py
│   ├── test_tflite.py
│   └── colab_run.ipynb
├── outputs/
│   ├── config.json
│   ├── metrics.json
│   └── visualization_test.png
├── requirements.txt
└── README.md
```

## Observações

A segmentação não fica perfeita em todas as imagens, principalmente porque foi usado um modelo pequeno, entrada 128x128 e um recorte reduzido do dataset.

