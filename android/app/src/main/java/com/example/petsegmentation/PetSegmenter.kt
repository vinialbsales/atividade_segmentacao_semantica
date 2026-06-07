package com.example.petsegmentation

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max

private const val MODEL_FILE = "pet_unet_fp32.tflite"
private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)

data class SegmentationResult(
    val maskBitmap: Bitmap,
    val elapsedMs: Long,
    val inputShape: IntArray,
    val outputShape: IntArray
)

class PetSegmenter(context: Context) : Closeable {
    private val interpreter: Interpreter

    init {
        val options = Interpreter.Options().apply {
            setNumThreads(4)
        }
        interpreter = Interpreter(loadModelFile(context, MODEL_FILE), options)
    }

    fun segment(bitmap: Bitmap): SegmentationResult {
        val inputShape = interpreter.getInputTensor(0).shape()
        require(inputShape.size == 4) { "Entrada esperada com 4 dimensões, recebido: ${inputShape.contentToString()}" }

        val isNchw = inputShape[1] == 3
        val inputHeight = if (isNchw) inputShape[2] else inputShape[1]
        val inputWidth = if (isNchw) inputShape[3] else inputShape[2]

        val resized = Bitmap.createScaledBitmap(bitmap, inputWidth, inputHeight, true)
        val inputBuffer = bitmapToInputBuffer(resized, inputShape, isNchw)

        val outputShape = interpreter.getOutputTensor(0).shape()
        val outputSize = outputShape.fold(1) { acc, value -> acc * value }
        val outputBuffer = ByteBuffer
            .allocateDirect(outputSize * 4)
            .order(ByteOrder.nativeOrder())

        val start = System.nanoTime()
        interpreter.run(inputBuffer, outputBuffer)
        val elapsedMs = (System.nanoTime() - start) / 1_000_000

        outputBuffer.rewind()
        val outputFloats = FloatArray(outputSize)
        outputBuffer.asFloatBuffer().get(outputFloats)

        val mask = outputToMask(outputFloats, outputShape)

        return SegmentationResult(
            maskBitmap = mask,
            elapsedMs = elapsedMs,
            inputShape = inputShape,
            outputShape = outputShape
        )
    }

    private fun bitmapToInputBuffer(bitmap: Bitmap, inputShape: IntArray, isNchw: Boolean): ByteBuffer {
        val height = bitmap.height
        val width = bitmap.width
        val pixels = IntArray(width * height)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)

        val buffer = ByteBuffer
            .allocateDirect(inputShape.fold(1) { acc, value -> acc * value } * 4)
            .order(ByteOrder.nativeOrder())

        if (isNchw) {
            // Formato exportado pelo PyTorch/LiteRT Torch: [1, 3, H, W]
            for (channel in 0 until 3) {
                for (y in 0 until height) {
                    for (x in 0 until width) {
                        val color = pixels[y * width + x]
                        val raw = when (channel) {
                            0 -> Color.red(color) / 255f
                            1 -> Color.green(color) / 255f
                            else -> Color.blue(color) / 255f
                        }
                        buffer.putFloat((raw - MEAN[channel]) / STD[channel])
                    }
                }
            }
        } else {
            // Caso o conversor gere entrada TensorFlow-like: [1, H, W, 3]
            for (y in 0 until height) {
                for (x in 0 until width) {
                    val color = pixels[y * width + x]
                    val r = Color.red(color) / 255f
                    val g = Color.green(color) / 255f
                    val b = Color.blue(color) / 255f
                    buffer.putFloat((r - MEAN[0]) / STD[0])
                    buffer.putFloat((g - MEAN[1]) / STD[1])
                    buffer.putFloat((b - MEAN[2]) / STD[2])
                }
            }
        }

        buffer.rewind()
        return buffer
    }

    private fun outputToMask(values: FloatArray, outputShape: IntArray): Bitmap {
        require(outputShape.size == 4) { "Saída esperada com 4 dimensões, recebido: ${outputShape.contentToString()}" }

        val isNchw = outputShape[1] == 2
        val height = if (isNchw) outputShape[2] else outputShape[1]
        val width = if (isNchw) outputShape[3] else outputShape[2]

        val pixels = IntArray(width * height)

        for (y in 0 until height) {
            for (x in 0 until width) {
                val bgLogit: Float
                val petLogit: Float

                if (isNchw) {
                    val planeSize = height * width
                    val index = y * width + x
                    bgLogit = values[index]
                    petLogit = values[planeSize + index]
                } else {
                    val base = (y * width + x) * 2
                    bgLogit = values[base]
                    petLogit = values[base + 1]
                }

                pixels[y * width + x] = if (petLogit > bgLogit) {
                    Color.argb(200, 0, 255, 0) // máscara vermelha translúcida
                } else {
                    Color.TRANSPARENT
                }
            }
        }

        return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
    }

    private fun loadModelFile(context: Context, modelName: String): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(modelName)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        return fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            fileDescriptor.startOffset,
            fileDescriptor.declaredLength
        )
    }

    override fun close() {
        interpreter.close()
    }
}
