package com.tanahike.ethiostudy

import android.content.Context
import com.tom_roush.pdfbox.android.PDFBoxResourceLoader
import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.text.PDFTextStripper
import java.io.ByteArrayInputStream
import java.net.HttpURLConnection
import java.net.URL

object BookProcessor {
    private var pdfInit = false

    fun init(context: Context) {
        if (!pdfInit) {
            PDFBoxResourceLoader.init(context.applicationContext)
            pdfInit = true
        }
    }

    fun extractBytesToPages(filename: String, bytes: ByteArray): List<Pair<Int, String>> {
        val pages = mutableListOf<Pair<Int, String>>()
        if (filename.lowercase().endsWith(".pdf")) {
            PDDocument.load(ByteArrayInputStream(bytes)).use { doc ->
                val stripper = PDFTextStripper()
                for (i in 1..doc.numberOfPages) {
                    stripper.startPage = i
                    stripper.endPage = i
                    val txt = stripper.getText(doc).trim()
                    if (txt.length > 20) pages.add(i to txt)
                }
            }
            return pages
        }
        val raw = String(bytes, Charsets.UTF_8).trim()
        var idx = 0
        var pageNum = 1
        while (idx < raw.length) {
            val end = minOf(raw.length, idx + 1500)
            val chunk = raw.substring(idx, end).trim()
            if (chunk.isNotEmpty()) pages.add(pageNum to chunk)
            idx = end
            pageNum++
        }
        return pages
    }

    fun downloadUrlBytes(urlStr: String, maxBytes: Int = 50 * 1024 * 1024): ByteArray {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            connectTimeout = 20_000
            readTimeout = 30_000
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", "EthioStudyPro/1.0")
        }
        return try {
            conn.inputStream.use { input ->
                val buf = ByteArray(16_384)
                val out = java.io.ByteArrayOutputStream()
                var total = 0
                while (true) {
                    val r = input.read(buf)
                    if (r == -1) break
                    total += r
                    if (total > maxBytes) throw RuntimeException("File too large (limit 50 MB).")
                    out.write(buf, 0, r)
                }
                out.toByteArray()
            }
        } finally {
            conn.disconnect()
        }
    }
}
