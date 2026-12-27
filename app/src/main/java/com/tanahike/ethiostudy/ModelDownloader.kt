package com.tanahike.ethiostudy

import java.io.File
import java.io.FileOutputStream
import java.io.InterruptedIOException
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.atomic.AtomicBoolean

data class DownloadProgress(
    val downloadedMb: Double = 0.0,
    val totalMb: Double = 0.0,
    val pct: Int = 0,
    val speedKbps: Double = 0.0
)

object ModelDownloader {

    fun downloadFileResumable(
        urlStr: String,
        dest: File,
        approxTotal: Long,
        cancelFlag: AtomicBoolean,
        onProgress: (downloaded: Long, total: Long, kbps: Double) -> Unit
    ) {
        dest.parentFile?.mkdirs()
        val part = File(dest.parentFile, "${dest.name}.part")
        var existing = if (part.exists()) part.length() else 0L

        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            connectTimeout = 25_000
            readTimeout = 30_000
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", "EthioStudyPro-Android/1.0")
            if (existing > 0L) setRequestProperty("Range", "bytes=$existing-")
        }

        try {
            val code = conn.responseCode
            if (code == 416 && part.exists()) {
                part.renameTo(dest)
                val sz = dest.length()
                onProgress(sz, sz, 0.0)
                return
            }
            if (code !in 200..299 && code != 206) {
                throw RuntimeException("HTTP $code for ${dest.name}")
            }
            val isPartial = code == 206
            if (!isPartial) existing = 0L

            val contentLen = conn.contentLengthLong
            val total = if (contentLen > 0L) existing + contentLen else maxOf(1L, approxTotal)

            var downloaded = existing
            val t0 = System.nanoTime()
            var lastEmit = 0L
            val buffer = ByteArray(65_536)

            conn.inputStream.use { input ->
                FileOutputStream(part, isPartial).use { out ->
                    while (true) {
                        if (cancelFlag.get()) throw InterruptedIOException("Paused by user.")
                        val read = input.read(buffer)
                        if (read == -1) break
                        out.write(buffer, 0, read)
                        downloaded += read
                        val now = System.nanoTime()
                        if (now - lastEmit >= 280_000_000L) {
                            lastEmit = now
                            val secs = ((now - t0) / 1e9).coerceAtLeast(0.1)
                            val kbps = ((downloaded - existing) / 1024.0) / secs
                            onProgress(downloaded, total, kbps)
                        }
                    }
                }
            }
            if (dest.exists()) dest.delete()
            if (!part.renameTo(dest)) {
                part.copyTo(dest, overwrite = true)
                part.delete()
            }
            onProgress(downloaded, downloaded, 0.0)
        } finally {
            conn.disconnect()
        }
    }

    fun downloadGroupResumable(
        dir: File,
        files: List<DownloadFile>,
        totalExpectedBytes: Long,
        cancelFlag: AtomicBoolean,
        onProgress: (DownloadProgress) -> Unit
    ) {
        dir.mkdirs()
        var completedPrefix = 0L
        for (f in files) {
            val dest = File(dir, f.filename)
            if (dest.exists() && dest.length() >= f.minValidBytes) {
                completedPrefix += dest.length()
                continue
            }
            downloadFileResumable(f.url, dest, f.approxBytes, cancelFlag) { dl, _, kbps ->
                val overall = completedPrefix + dl
                val pct = ((overall * 100L) / maxOf(1L, totalExpectedBytes)).toInt().coerceIn(0, 99)
                onProgress(
                    DownloadProgress(
                        downloadedMb = Math.round((overall / 1_048_576.0) * 10.0) / 10.0,
                        totalMb = Math.round((totalExpectedBytes / 1_048_576.0) * 10.0) / 10.0,
                        pct = pct,
                        speedKbps = Math.round(kbps * 10.0) / 10.0
                    )
                )
            }
            completedPrefix += dest.length()
        }
        val mb = Math.round((totalExpectedBytes / 1_048_576.0) * 10.0) / 10.0
        onProgress(DownloadProgress(mb, mb, 100, 0.0))
    }
}
