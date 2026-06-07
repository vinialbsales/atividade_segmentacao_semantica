# App Android - Segmentação Semântica com TFLite

Este app é a parte de implantação da atividade.

## O que o app faz

1. Permite selecionar uma imagem do armazenamento do smartphone.
2. Redimensiona e normaliza a imagem usando os mesmos parâmetros do treinamento.
3. Executa o modelo `pet_unet_fp32.tflite` localmente com `org.tensorflow.lite.Interpreter`.
4. Gera uma máscara binária pet/fundo.
5. Sobrepõe a máscara vermelha translúcida à imagem original.

## Antes de abrir no Android Studio

Treine e exporte o modelo no diretório raiz do projeto:

```bash
python training/train_pet_unet.py --output_dir ./outputs --export_tflite
```

Copie o modelo para assets:

```bash
cp outputs/pet_unet_fp32.tflite android/app/src/main/assets/pet_unet_fp32.tflite
```

A estrutura deve ficar assim:

```text
android/app/src/main/assets/pet_unet_fp32.tflite
```

## Como executar

1. Abra a pasta `android/` no Android Studio.
2. Faça o Gradle Sync.
3. Conecte um smartphone físico com modo desenvolvedor e depuração USB ativados.
4. Clique em Run.
5. No app, selecione uma imagem de pet e pressione `Executar segmentação`.

## Observações importantes

- O modelo foi exportado em FP32, conforme solicitado na atividade.
- A entrada esperada pode ser `[1, 3, H, W]` se exportada pelo LiteRT Torch a partir de PyTorch. O código também aceita `[1, H, W, 3]`.
- A saída pode ser `[1, 2, H, W]` ou `[1, H, W, 2]`; o app detecta o formato automaticamente.
- A classe 0 é fundo e a classe 1 é pet.

