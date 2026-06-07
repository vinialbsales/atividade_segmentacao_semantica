package com.example.petsegmentation

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity

class MainActivity : AppCompatActivity() {
    private lateinit var originalImageView: ImageView
    private lateinit var resultImageView: ImageView
    private lateinit var selectImageButton: Button
    private lateinit var runButton: Button
    private lateinit var statusText: TextView

    private var selectedBitmap: Bitmap? = null
    private var segmenter: PetSegmenter? = null

    private val imagePicker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) {
            selectedBitmap = uriToBitmap(uri)
            originalImageView.setImageBitmap(selectedBitmap)
            resultImageView.setImageBitmap(null)
            runButton.isEnabled = true
            statusText.text = "Imagem selecionada. Clique em Executar segmentação."
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        originalImageView = findViewById(R.id.originalImageView)
        resultImageView = findViewById(R.id.resultImageView)
        selectImageButton = findViewById(R.id.selectImageButton)
        runButton = findViewById(R.id.runButton)
        statusText = findViewById(R.id.statusText)

        selectImageButton.setOnClickListener {
            imagePicker.launch("image/*")
        }

        runButton.setOnClickListener {
            runSegmentation()
        }
    }

    private fun runSegmentation() {
        val bitmap = selectedBitmap ?: return
        runButton.isEnabled = false
        statusText.text = "Executando inferência local..."

        Thread {
            try {
                val localSegmenter = segmenter ?: PetSegmenter(this).also { segmenter = it }
                val result = localSegmenter.segment(bitmap)
                val overlay = overlayMask(bitmap, result.maskBitmap)

                runOnUiThread {
                    resultImageView.setImageBitmap(overlay)
                    statusText.text = "Inferência concluída em ${result.elapsedMs} ms\n" +
                        "Entrada: ${result.inputShape.contentToString()} | Saída: ${result.outputShape.contentToString()}"
                    runButton.isEnabled = true
                }
            } catch (error: Exception) {
                runOnUiThread {
                    statusText.text = "Erro: ${error.message}\n" +
                        "Verifique se pet_unet_fp32.tflite está em app/src/main/assets/."
                    runButton.isEnabled = true
                }
            }
        }.start()
    }

    private fun overlayMask(original: Bitmap, mask: Bitmap): Bitmap {
        val output = original.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(output)
        val scaledMask = Bitmap.createScaledBitmap(mask, original.width, original.height, false)
        canvas.drawBitmap(scaledMask, 0f, 0f, null)
        return output
    }

    @Suppress("DEPRECATION")
    private fun uriToBitmap(uri: Uri): Bitmap {
        val bitmap = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val source = ImageDecoder.createSource(contentResolver, uri)
            ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                decoder.isMutableRequired = true
            }
        } else {
            MediaStore.Images.Media.getBitmap(contentResolver, uri)
        }
        return bitmap.copy(Bitmap.Config.ARGB_8888, true)
    }

    override fun onDestroy() {
        segmenter?.close()
        super.onDestroy()
    }
}
