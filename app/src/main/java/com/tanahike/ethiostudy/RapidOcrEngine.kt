package com.tanahike.ethiostudy

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Rect
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.io.File
import java.nio.FloatBuffer
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class RapidOcrEngine(private val context: Context) {

    val modelDir = File(context.filesDir, "models_cache/rapid_ocr").apply { mkdirs() }
    private val env by lazy { OrtEnvironment.getEnvironment() }
    private var detSession: OrtSession? = null
    private var recSession: OrtSession? = null
    private var dict: List<String> = emptyList()

    @Volatile var downloading = false
    @Volatile var lastError = ""
    @Volatile var progress = DownloadProgress()
    val cancelFlag = AtomicBoolean(false)

    fun isDownloaded(): Boolean =
        ModelRegistry.RAPID_OCR_FILES.all {
            val f = File(modelDir, it.filename)
            f.exists() && f.length() >= it.minValidBytes
        }

    fun startDownloadBg(onFinished: () -> Unit) {
        if (downloading || isDownloaded()) return
        cancelFlag.set(false)
        downloading = true
        lastError = ""
        Thread {
            try {
                ModelDownloader.downloadGroupResumable(
                    modelDir,
                    ModelRegistry.RAPID_OCR_FILES,
                    ModelRegistry.RAPID_OCR_TOTAL_BYTES,
                    cancelFlag
                ) { p -> progress = p }
                ensureLoaded()
            } catch (e: Exception) {
                lastError = if (cancelFlag.get()) "Paused (tap card to resume)." else "Download failed: ${e.message}"
            } finally {
                downloading = false
                onFinished()
            }
        }.start()
    }

    fun cancelDownload() = cancelFlag.set(true)

    @Synchronized
    private fun ensureLoaded() {
        if (detSession != null && recSession != null && dict.isNotEmpty()) return
        if (!isDownloaded()) throw IllegalStateException("RapidOCR ONNX models not downloaded.")
        val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }
        detSession = env.createSession(File(modelDir, "det.onnx").absolutePath, opts)
        recSession = env.createSession(File(modelDir, "rec.onnx").absolutePath, opts)
        val lines = File(modelDir, "dict.txt").readLines(Charsets.UTF_8).toMutableList()
        lines.add(" ")
        dict = lines
    }

    fun recognizeBytes(imgBytes: ByteArray): Pair<String, String> {
        val bmp = BitmapFactory.decodeByteArray(imgBytes, 0, imgBytes.size)
            ?: return "" to "Invalid image"
        if (isDownloaded()) {
            try {
                ensureLoaded()
                val text = runRapidOcrOnnx(bmp)
                if (text.isNotBlank()) return text to "RapidOCR ONNX"
            } catch (e: Exception) {
                lastError = e.message ?: "RapidOCR failed"
            }
        }
        val fallback = runMlKitFallback(bmp)
        return fallback to if (fallback.isNotBlank()) "ML Kit OCR" else "OCR Empty"
    }

    private fun runRapidOcrOnnx(src: Bitmap): String {
        val det = detSession!!
        val rec = recSession!!

        val maxSide = 960f
        val scale = min(1f, maxSide / max(src.width, src.height))
        val targetW = max(32, (ceil((src.width * scale) / 32.0) * 32).toInt())
        val targetH = max(32, (ceil((src.height * scale) / 32.0) * 32).toInt())
        val detBmp = Bitmap.createScaledBitmap(src, targetW, targetH, true)

        val hw = targetW * targetH
        val detPixels = IntArray(hw)
        detBmp.getPixels(detPixels, 0, targetW, 0, 0, targetW, targetH)
        val detBuf = FloatBuffer.allocate(3 * hw)
        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)

        for (i in 0 until hw) detBuf.put(i, ((detPixels[i] shr 16 and 0xFF) / 255f - mean[0]) / std[0])
        for (i in 0 until hw) detBuf.put(hw + i, ((detPixels[i] shr 8 and 0xFF) / 255f - mean[1]) / std[1])
        for (i in 0 until hw) detBuf.put(2 * hw + i, ((detPixels[i] and 0xFF) / 255f - mean[2]) / std[2])
        detBuf.rewind()

        val detInputName = det.inputNames.first()
        val probMap = OnnxTensor.createTensor(env, detBuf, longArrayOf(1, 3, targetH.toLong(), targetW.toLong())).use { t ->
            det.run(mapOf(detInputName to t)).use { res ->
                extractProbMap(res[0].value, targetH, targetW)
            }
        }

        val boxes = extractBoxes(probMap, targetW, targetH, src.width, src.height)
        if (boxes.isEmpty()) return ""

        // Sort top-to-bottom, grouping lines within 18px vertical tolerance
        val sorted = boxes.sortedWith(Comparator { a, b ->
            val ay = (a.top + a.bottom) / 2
            val by = (b.top + b.bottom) / 2
            if (kotlin.math.abs(ay - by) < max(a.height(), b.height()) * 0.5) a.left - b.left else ay - by
        })

        val lines = StringBuilder()
        var prevCenterY = -1
        var prevLineH = 20
        val recInputName = rec.inputNames.first()

        for (box in sorted) {
            val cw = box.width().coerceAtLeast(1)
            val ch = box.height().coerceAtLeast(1)
            val crop = Bitmap.createBitmap(src, box.left, box.top, cw, ch)
            val recH = 48
            val recW = ((cw * recH.toFloat()) / ch).roundToInt().coerceIn(16, 960)
            val recBmp = Bitmap.createScaledBitmap(crop, recW, recH, true)

            val rhw = recW * recH
            val rPixels = IntArray(rhw)
            recBmp.getPixels(rPixels, 0, recW, 0, 0, recW, recH)
            val rBuf = FloatBuffer.allocate(3 * rhw)
            for (i in 0 until rhw) rBuf.put(i, ((rPixels[i] shr 16 and 0xFF) / 255f - 0.5f) / 0.5f)
            for (i in 0 until rhw) rBuf.put(rhw + i, ((rPixels[i] shr 8 and 0xFF) / 255f - 0.5f) / 0.5f)
            for (i in 0 until rhw) rBuf.put(2 * rhw + i, ((rPixels[i] and 0xFF) / 255f - 0.5f) / 0.5f)
            rBuf.rewind()

            val decoded = OnnxTensor.createTensor(env, rBuf, longArrayOf(1, 3, recH.toLong(), recW.toLong())).use { t ->
                rec.run(mapOf(recInputName to t)).use { res ->
                    decodeCtc(res[0].value)
                }
            }.trim()

            if (decoded.isNotEmpty()) {
                val cy = (box.top + box.bottom) / 2
                if (prevCenterY != -1) {
                    if (kotlin.math.abs(cy - prevCenterY) > max(ch, prevLineH) * 0.55) {
                        lines.append('\n')
                    } else {
                        lines.append(' ')
                    }
                }
                lines.append(decoded)
                prevCenterY = cy
                prevLineH = ch
            }
        }
        return lines.toString().trim()
    }

    @Suppress("UNCHECKED_CAST")
    private fun extractProbMap(raw: Any?, h: Int, w: Int): FloatArray {
        val out = FloatArray(h * w)
        if (raw is Array<*>) {
            val b0 = raw[0]
            if (b0 is Array<*>) {
                val c0 = b0[0]
                if (c0 is Array<*>) {
                    for (y in 0 until min(h, c0.size)) {
                        val row = c0[y] as FloatArray
                        System.arraycopy(row, 0, out, y * w, min(w, row.size))
                    }
                }
            }
        }
        return out
    }

    private fun extractBoxes(prob: FloatArray, w: Int, h: Int, origW: Int, origH: Int): List<Rect> {
        val visited = BooleanArray(w * h)
        val queue = IntArray(w * h)
        val boxes = mutableListOf<Rect>()
        val sx = origW.toFloat() / w
        val sy = origH.toFloat() / h

        for (idx in 0 until w * h) {
            if (visited[idx] || prob[idx] < 0.30f) continue
            var head = 0
            var tail = 0
            queue[tail++] = idx
            visited[idx] = true
            var minX = w; var maxX = 0
            var minY = h; var maxY = 0

            while (head < tail) {
                val cur = queue[head++]
                val x = cur % w
                val y = cur / w
                if (x < minX) minX = x; if (x > maxX) maxX = x
                if (y < minY) minY = y; if (y > maxY) maxY = y

                if (x + 1 < w) {
                    val n = cur + 1
                    if (!visited[n] && prob[n] >= 0.30f) { visited[n] = true; queue[tail++] = n }
                }
                if (x - 1 >= 0) {
                    val n = cur - 1
                    if (!visited[n] && prob[n] >= 0.30f) { visited[n] = true; queue[tail++] = n }
                }
                if (y + 1 < h) {
                    val n = cur + w
                    if (!visited[n] && prob[n] >= 0.30f) { visited[n] = true; queue[tail++] = n }
                }
                if (y - 1 >= 0) {
                    val n = cur - w
                    if (!visited[n] && prob[n] >= 0.30f) { visited[n] = true; queue[tail++] = n }
                }
            }
            val bw = maxX - minX + 1
            val bh = maxY - minY + 1
            if (bw >= 6 && bh >= 4 && tail >= 12) {
                val padX = (bw * 0.04f + 4f).toInt()
                val padY = (bh * 0.25f + 3f).toInt()
                val l = ((minX * sx).toInt() - padX).coerceIn(0, origW - 2)
                val t = ((minY * sy).toInt() - padY).coerceIn(0, origH - 2)
                val r = ((maxX * sx).toInt() + padX).coerceIn(l + 2, origW)
                val b = ((maxY * sy).toInt() + padY).coerceIn(t + 2, origH)
                boxes.add(Rect(l, t, r, b))
            }
        }
        return boxes
    }

    @Suppress("UNCHECKED_CAST")
    private fun decodeCtc(raw: Any?): String {
        val batch = raw as? Array<*> ?: return ""
        val steps = batch[0] as? Array<FloatArray> ?: return ""
        val sb = StringBuilder()
        var lastIdx = 0
        for (logits in steps) {
            var bestIdx = 0
            var bestVal = Float.NEGATIVE_INFINITY
            for (i in logits.indices) {
                if (logits[i] > bestVal) {
                    bestVal = logits[i]
                    bestIdx = i
                }
            }
            if (bestIdx != 0 && bestIdx != lastIdx) {
                val dictIdx = bestIdx - 1
                if (dictIdx in dict.indices) sb.append(dict[dictIdx])
            }
            lastIdx = bestIdx
        }
        return sb.toString()
    }

    private fun runMlKitFallback(bmp: Bitmap): String {
        val latch = CountDownLatch(1)
        var result = ""
        val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
        recognizer.process(InputImage.fromBitmap(bmp, 0))
            .addOnSuccessListener { visionText ->
                result = visionText.text.trim()
                latch.countDown()
            }
            .addOnFailureListener {
                latch.countDown()
            }
        latch.await(15, TimeUnit.SECONDS)
        return result
    }
}
