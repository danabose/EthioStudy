package com.tanahike.ethiostudy

import android.app.ActivityManager
import android.content.Context
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

class LlamaEngine(private val context: Context) {

    interface TokenCallback {
        fun onToken(utf8Bytes: ByteArray)
    }

    companion object {
        init {
            System.loadLibrary("ethiostudy_llama")
        }
    }

    private external fun nativeLoad(modelPath: String, nCtx: Int, nThreads: Int): Boolean
    private external fun nativeGenerate(prompt: String, maxTokens: Int, temperature: Float, callback: TokenCallback): Int
    private external fun nativeStop()
    private external fun nativeUnload()

    val modelsDir = File(context.filesDir, "models_cache/gguf").apply { mkdirs() }

    @Volatile var activeKey: String? = null
    @Volatile var downloadingKey: String? = null
    @Volatile var lastError: String = ""
    @Volatile var progress: DownloadProgress = DownloadProgress()
    val cancelFlag = AtomicBoolean(false)

    private fun optimalCtx(): Int {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        val totalGb = mi.totalMem / (1024.0 * 1024.0 * 1024.0)
        return when {
            totalGb >= 7.5 -> 4096
            totalGb >= 5.0 -> 3072
            else -> 2048
        }
    }

    private fun optimalThreads(): Int {
        val cores = Runtime.getRuntime().availableProcessors()
        return cores.coerceIn(2, 4)
    }

    fun getCachedFile(key: String): File? {
        val spec = ModelRegistry.findHakim(key) ?: return null
        val file = File(modelsDir, spec.filename)
        return if (file.exists() && file.length() > 10L * 1024L * 1024L) file else null
    }

    fun autoLoadFirstCached() {
        for (k in listOf("hakim-1.5b", "hakim-0.5b", "hakim-0.6b", "hakim-3b")) {
            if (getCachedFile(k) != null) {
                loadFromCache(k)
                return
            }
        }
    }

    fun loadFromCache(key: String): Boolean {
        val file = getCachedFile(key) ?: run {
            lastError = "Model file not downloaded yet."
            return false
        }
        val ok = nativeLoad(file.absolutePath, optimalCtx(), optimalThreads())
        if (ok) {
            activeKey = key
            lastError = ""
        } else {
            activeKey = null
            lastError = "Failed to initialize model in memory."
        }
        return ok
    }

    fun isReady(): Boolean = activeKey != null

    fun stopGeneration() = nativeStop()

    fun generateStream(
        systemPrompt: String,
        userPrompt: String,
        maxTokens: Int = 580,
        temperature: Float = 0.25f,
        onChunk: (String) -> Unit
    ): Pair<String, Int> {
        val prompt = "<|im_start|>system\n$systemPrompt<|im_end|>\n<|im_start|>user\n$userPrompt<|im_end|>\n<|im_start|>assistant\n"
        val sb = StringBuilder()
        val count = nativeGenerate(prompt, maxTokens, temperature, object : TokenCallback {
            override fun onToken(utf8Bytes: ByteArray) {
                val piece = String(utf8Bytes, Charsets.UTF_8)
                sb.append(piece)
                onChunk(piece)
            }
        })
        return sb.toString().trim() to count
    }

    fun generateBlocking(systemPrompt: String, userPrompt: String, maxTokens: Int = 750): String {
        if (!isReady()) return ""
        return generateStream(systemPrompt, userPrompt, maxTokens, 0.25f) {}.first
    }

    fun startDownloadBg(key: String, onFinished: () -> Unit) {
        val spec = ModelRegistry.findHakim(key) ?: return
        if (downloadingKey != null) return
        cancelFlag.set(false)
        downloadingKey = key
        lastError = ""
        progress = DownloadProgress(0.0, Math.round((spec.approxBytes / 1_048_576.0) * 10.0) / 10.0, 0, 0.0)

        Thread {
            try {
                val dest = File(modelsDir, spec.filename)
                ModelDownloader.downloadFileResumable(spec.url, dest, spec.approxBytes, cancelFlag) { dl, total, kbps ->
                    val pct = ((dl * 100L) / maxOf(1L, total)).toInt().coerceIn(0, 99)
                    progress = DownloadProgress(
                        downloadedMb = Math.round((dl / 1_048_576.0) * 10.0) / 10.0,
                        totalMb = Math.round((total / 1_048_576.0) * 10.0) / 10.0,
                        pct = pct,
                        speedKbps = Math.round(kbps * 10.0) / 10.0
                    )
                }
                progress = progress.copy(pct = 100)
                loadFromCache(key)
            } catch (e: Exception) {
                lastError = if (cancelFlag.get()) "Paused (tap card to resume)." else "Download failed: ${e.message}"
            } finally {
                downloadingKey = null
                onFinished()
            }
        }.start()
    }

    fun cancelDownload() = cancelFlag.set(true)
    fun release() = nativeUnload()
}
