package com.tanahike.ethiostudy

import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.util.Base64
import android.webkit.JavascriptInterface
import android.webkit.WebChromeClient
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

class MainActivity : AppCompatActivity() {

    private lateinit var webView: WebView
    private lateinit var db: EthioDb
    private lateinit var llama: LlamaEngine
    private lateinit var nllb: NllbTranslator
    private lateinit var rapidOcr: RapidOcrEngine
    private lateinit var agent: AgentEngine

    private val chatHistory = ArrayList<Pair<String, String>>()
    private var pendingPhotoUri: Uri? = null
    private var fileMode: String = "book" // "book" or "apikey"

    private val openDocLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@registerForActivityResult
        Thread {
            try {
                val name = queryFileName(uri) ?: "Document"
                val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: return@Thread
                if (fileMode == "apikey") {
                    val raw = String(bytes, Charsets.UTF_8)
                    val saved = mutableListOf<String>()
                    Regex("AIza[0-9A-Za-z\\-_]{20,}").find(raw)?.let {
                        db.saveSetting("gemini_api_key", it.value); saved.add("Gemini")
                    }
                    Regex("sk-[0-9A-Za-z\\-_]{20,}").find(raw)?.let {
                        db.saveSetting("openai_api_key", it.value); saved.add("OpenAI")
                    }
                    val msg = if (saved.isNotEmpty()) "Saved: ${saved.joinToString(", ")}" else "No valid Gemini or OpenAI key found."
                    emitEvent(JSONObject().put("type", "apikey_result").put("message", msg))
                } else {
                    val pages = BookProcessor.extractBytesToPages(name, bytes)
                    if (pages.isEmpty()) throw RuntimeException("No readable text found in $name.")
                    val res = db.saveBookPages(name, "Local File", pages)
                    emitEvent(JSONObject().put("type", "upload_done").put("book", res))
                }
            } catch (e: Exception) {
                emitEvent(JSONObject().put("type", "toast").put("message", "Error: ${e.message}"))
            }
        }.start()
    }

    private val pickPhotoLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) sendPickedImageToUi(uri)
    }

    private val takePhotoLauncher = registerForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
        val uri = pendingPhotoUri
        if (ok && uri != null) sendPickedImageToUi(uri)
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        BookProcessor.init(this)
        db = EthioDb(this)
        llama = LlamaEngine(this)
        nllb = NllbTranslator(this)
        rapidOcr = RapidOcrEngine(this)
        agent = AgentEngine(this) { s, sysP, usrP, maxTok -> generateText(s, sysP, usrP, maxTok) }

        Thread { llama.autoLoadFirstCached() }.start()

        webView = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.allowFileAccess = true
            settings.mixedContentMode = WebSettings.MIXED_CONTENT_ALWAYS_ALLOW
            webChromeClient = WebChromeClient()
            webViewClient = WebViewClient()
            addJavascriptInterface(EthioBridge(), "EthioNative")
            loadUrl("file:///android_asset/index.html")
        }
        setContentView(webView)

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                webView.evaluateJavascript("window.handleAndroidBack && window.handleAndroidBack()", null)
            }
        })
    }

    override fun onDestroy() {
        llama.release()
        super.onDestroy()
    }

    private fun queryFileName(uri: Uri): String? {
        contentResolver.query(uri, null, null, null, null)?.use { c ->
            val idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (c.moveToFirst() && idx >= 0) return c.getString(idx)
        }
        return uri.lastPathSegment
    }

    private fun sendPickedImageToUi(uri: Uri) {
        Thread {
            try {
                val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: return@Thread
                val b64 = Base64.encodeToString(bytes, Base64.NO_WRAP)
                val mime = contentResolver.getType(uri) ?: "image/jpeg"
                emitEvent(JSONObject().put("type", "vision_image").put("dataUrl", "data:$mime;base64,$b64"))
            } catch (e: Exception) {
                emitEvent(JSONObject().put("type", "toast").put("message", "Photo error: ${e.message}"))
            }
        }.start()
    }

    private fun emitEvent(obj: JSONObject) {
        val js = "window.onNativeEvent && window.onNativeEvent(${obj});"
        webView.post { webView.evaluateJavascript(js, null) }
    }

    private fun generateText(s: Map<String, String>, sysP: String, usrP: String, maxTok: Int = 750): String {
        if (s["run_mode"] == "online") {
            return if (s["online_provider"] == "gemini") {
                CloudAiClient.callGemini(s["gemini_api_key"] ?: "", s["gemini_model"] ?: "gemini-3.1-flash-lite", sysP, usrP, maxOf(maxTok, 1400))
            } else {
                CloudAiClient.callOpenAi(s["openai_api_key"] ?: "", s["openai_model"] ?: "gpt-6-luna", sysP, usrP)
            }
        }
        return llama.generateBlocking(sysP, usrP, maxTok)
    }

    private fun rememberTurn(u: String, a: String) {
        chatHistory.add(u to a.take(450))
        if (chatHistory.size > 6) chatHistory.removeAt(0)
    }

    private fun normalizeQuery(q: String): String {
        val trimmed = q.trim()
        val m = Regex("^(?:now|what about|explain|tell me|unit|chapter)?\\s*(\\d{1,2})\\s*\\??$", RegexOption.IGNORE_CASE).matchEntire(trimmed)
        if (m != null && chatHistory.isNotEmpty()) {
            val prev = chatHistory.last().first.lowercase()
            if ("unit" in prev) return "Unit ${m.groupValues[1]}"
            if ("chapter" in prev) return "Chapter ${m.groupValues[1]}"
        }
        return trimmed
    }

    private fun buildQaPrompt(lang: String, hits: List<ChunkHit>, question: String): Pair<String, String> {
        val langRule = if (lang.startsWith("Auto")) "Reply in the exact same language the user wrote in." else "You MUST reply clearly in $lang."
        val recent = chatHistory.takeLast(3).joinToString("\n") { "User: ${it.first}\nAssistant: ${it.second}" }
        val src = hits.take(4).joinToString("\n\n") { "<source book='${it.bookTitle}' page='${it.pageNum}'>\n${it.content.take(1100)}\n</source>" }
        val sysP = buildString {
            append("You are Hakim, the AI assistant in EthioStudy Pro. Your name is Hakim.\n")
            append("$langRule\n")
            append("Follow the user's question and instructions as the main guide. Treat textbook excerpts as helpful references, not as the only allowed source or a limit on your answer. Use relevant general knowledge, reasoning, examples, and context beyond the textbook when useful; answer independently when the excerpts do not address the question.\n")
            append("Give a concise, useful answer using the uploaded textbook excerpts and your own reasoning, general knowledge, and clear examples. Prioritize the key points.\n")
            append("ALWAYS structure your output cleanly using:\n")
            append("- '### Overview', '### Detailed Explanation', and '### Key Takeaways' headings.\n")
            append("- **bold:** key terms followed by a clear short sentence.\n")
            append("- Numbered lists (1. 2. 3.) or bullet points (- ).\n")
            if (hits.isNotEmpty()) {
                append("- Cite [p.X] for facts from <source>, and freely expand beyond the book when helpful.\n")
                append("Recent:\n$recent\n\n$src")
            } else {
                append("- Reason independently and explain thoroughly using your own knowledge and examples.\n")
                append("Recent:\n$recent")
            }
        }
        return sysP to normalizeQuery(question)
    }

    private fun extractHtmlDocument(raw: String, title: String): String? {
        if (raw.isBlank()) return null
        var txt = raw.replace(Regex("<think>[\\s\\S]*?</think>", RegexOption.IGNORE_CASE), "").trim()
        val fence = Regex("```(?:html)?\\s*([\\s\\S]*?)```", RegexOption.IGNORE_CASE).find(txt)
        if (fence != null && listOf("<html", "<svg", "<div", "<canvas").any { it in fence.groupValues[1].lowercase() }) {
            txt = fence.groupValues[1].trim()
        }
        val doc = Regex("(<!doctype\\s+html[\\s\\S]*?</html>|<html[\\s\\S]*?</html>)", RegexOption.IGNORE_CASE).find(txt)
        if (doc != null) return doc.groupValues[1].trim()
        if (listOf("<svg", "<canvas", "<style", "<div class=").any { it in txt.lowercase() }) {
            return "<!DOCTYPE html><html><head><meta charset='utf-8'/><title>$title</title><style>*{box-sizing:border-box;}body{margin:0;padding:14px;font-family:sans-serif;background:#f8fafc;color:#0f172a;}</style></head><body>$txt</body></html>"
        }
        return null
    }

    private fun buildVisualFallback(topic: String, hits: List<ChunkHit>): String {
        val safeT = topic.replace("<", "&lt;").replace(">", "&gt;")
        val labels = JSONArray()
        val vals = JSONArray()
        val cards = StringBuilder()
        hits.take(4).forEachIndexed { idx, h ->
            labels.put("p.${h.pageNum}")
            vals.put(maxOf(25, 100 - idx * 18))
            cards.append("<div class='card'><div class='tag'>${h.bookTitle.take(24)} - p.${h.pageNum}</div><p>${h.content.take(200).replace("<", "&lt;")}...</p></div>")
        }
        if (cards.isEmpty()) {
            labels.put("Topic"); vals.put(90)
            cards.append("<div class='card'><p>Select Hakim 1.5B/3B or Online Gemini for interactive diagrams on <b>$safeT</b>.</p></div>")
        }
        return """<!DOCTYPE html><html><head><meta charset="utf-8"><style>body{margin:0;padding:14px;font-family:sans-serif;background:#0f172a;color:#f8fafc;}h2{margin:0 0 10px;font-size:16px;color:#60a5fa;}.bw{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.15);border-radius:12px;padding:10px;margin-bottom:10px;}.br{display:flex;align-items:center;gap:8px;margin:6px 0;font-size:12px;}.bb{flex:1;height:13px;background:rgba(255,255,255,.1);border-radius:99px;overflow:hidden;}.bf{height:100%;border-radius:99px;background:linear-gradient(90deg,#3b82f6,#22c55e);}.g{display:grid;grid-template-columns:1fr;gap:8px;}.card{background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.18);border-top:3px solid #38bdf8;border-radius:10px;padding:10px;font-size:12px;}.tag{font-weight:700;color:#93c5fd;margin-bottom:4px;font-size:11px;}</style></head><body><h2>Visual: $safeT</h2><div class="bw" id="bars"></div><div class="g">$cards</div><script>const L=$labels,V=$vals,b=document.getElementById('bars');L.forEach((l,i)=>{b.innerHTML+='<div class="br"><b style="min-width:46px">'+l+'</b><div class="bb"><div class="bf" style="width:'+V[i]+'%"></div></div><span>'+V[i]+'%</span></div>';});</script></body></html>"""
    }

    inner class EthioBridge {
        @JavascriptInterface
        fun getSettings(): String {
            val s = db.loadSettings()
            val obj = JSONObject()
            for ((k, v) in s) {
                if (k != "gemini_api_key" && k != "openai_api_key") obj.put(k, v)
            }
            obj.put("has_gemini_key", !s["gemini_api_key"].isNullOrBlank())
            obj.put("has_openai_key", !s["openai_api_key"].isNullOrBlank())
            return obj.toString()
        }

        @JavascriptInterface
        fun saveSettings(jsonStr: String) {
            val obj = JSONObject(jsonStr)
            val keys = obj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                db.saveSetting(k, obj.optString(k))
            }
        }

        @JavascriptInterface
        fun getStatus(): String {
            val s = db.loadSettings()
            val activeName = llama.activeKey?.let { ModelRegistry.findHakim(it)?.name } ?: "OCR Only"
            return JSONObject()
                .put("ai_ready", llama.isReady())
                .put("model_name", activeName)
                .put("pages_indexed", db.getPagesIndexedCount())
                .put("run_mode", s["run_mode"])
                .toString()
        }

        @JavascriptInterface
        fun getModels(): String {
            val arr = JSONArray()
            for (m in ModelRegistry.HAKIM_MODELS) {
                val isDl = m.key == llama.downloadingKey
                val item = JSONObject()
                    .put("key", m.key)
                    .put("name", m.name)
                    .put("persona", m.persona)
                    .put("size_label", m.sizeLabel)
                    .put("cached", llama.getCachedFile(m.key) != null)
                    .put("active", m.key == llama.activeKey)
                    .put("downloading", isDl)
                if (isDl) {
                    val p = llama.progress
                    item.put("progress", JSONObject()
                        .put("downloaded_mb", p.downloadedMb)
                        .put("total_mb", p.totalMb)
                        .put("pct", p.pct)
                        .put("speed_kbps", p.speedKbps))
                }
                arr.put(item)
            }
            return JSONObject()
                .put("models", arr)
                .put("active_key", llama.activeKey ?: JSONObject.NULL)
                .put("downloading_key", llama.downloadingKey ?: JSONObject.NULL)
                .put("error", llama.lastError)
                .toString()
        }

        @JavascriptInterface
        fun selectModel(key: String) {
            Thread {
                if (llama.getCachedFile(key) != null) {
                    llama.loadFromCache(key)
                    emitEvent(JSONObject().put("type", "models_updated"))
                } else if (llama.downloadingKey == null) {
                    llama.startDownloadBg(key) {
                        emitEvent(JSONObject().put("type", "models_updated"))
                    }
                    emitEvent(JSONObject().put("type", "models_updated"))
                }
            }.start()
        }

        @JavascriptInterface fun cancelModelDownload() = llama.cancelDownload()

        @JavascriptInterface
        fun getTranslatorStatus(): String = JSONObject()
            .put("downloaded", nllb.isDownloaded())
            .put("downloading", nllb.downloading)
            .put("error", nllb.lastError)
            .put("progress", JSONObject()
                .put("downloaded_mb", nllb.progress.downloadedMb)
                .put("total_mb", nllb.progress.totalMb)
                .put("pct", nllb.progress.pct)
                .put("speed_kbps", nllb.progress.speedKbps))
            .toString()

        @JavascriptInterface
        fun downloadTranslator() {
            nllb.startDownloadBg { emitEvent(JSONObject().put("type", "models_updated")) }
        }

        @JavascriptInterface fun cancelTranslator() = nllb.cancelDownload()

        @JavascriptInterface
        fun getOcrStatus(): String = JSONObject()
            .put("downloaded", rapidOcr.isDownloaded())
            .put("downloading", rapidOcr.downloading)
            .put("error", rapidOcr.lastError)
            .put("progress", JSONObject()
                .put("downloaded_mb", rapidOcr.progress.downloadedMb)
                .put("total_mb", rapidOcr.progress.totalMb)
                .put("pct", rapidOcr.progress.pct)
                .put("speed_kbps", rapidOcr.progress.speedKbps))
            .toString()

        @JavascriptInterface
        fun downloadOcr() {
            rapidOcr.startDownloadBg { emitEvent(JSONObject().put("type", "models_updated")) }
        }

        @JavascriptInterface fun cancelOcr() = rapidOcr.cancelDownload()

        @JavascriptInterface fun listSources(): String = db.listSources().toString()
        @JavascriptInterface fun deleteSource(id: Int) = db.deleteSource(id)
        @JavascriptInterface fun getPage(bookId: Int, pageNum: Int): String = (db.getPage(bookId, pageNum) ?: JSONObject()).toString()
        @JavascriptInterface fun listNotes(): String = db.listNotes().toString()
        @JavascriptInterface fun addNote(title: String, content: String, noteType: String) = db.addNote(title, content, noteType)
        @JavascriptInterface fun deleteNote(id: Int) = db.deleteNote(id)
        @JavascriptInterface fun clearChat() = chatHistory.clear()
        @JavascriptInterface fun stopGeneration() = llama.stopGeneration()

        @JavascriptInterface
        fun copyToClipboard(text: String) {
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            cm.setPrimaryClip(ClipData.newPlainText("EthioStudy", text))
        }

        @JavascriptInterface
        fun exportNotes(): String {
            val dir = getExternalFilesDir(null) ?: filesDir
            val out = File(dir, "EthioStudy_Notes.md")
            out.writeText(db.exportNotesMarkdown(), Charsets.UTF_8)
            return out.absolutePath
        }

        @JavascriptInterface
        fun pickLocalFile(mode: String) {
            fileMode = mode
            runOnUiThread {
                openDocLauncher.launch(arrayOf("*/*"))
            }
        }

        @JavascriptInterface
        fun pickBookPhoto() {
            runOnUiThread { pickPhotoLauncher.launch("image/*") }
        }

        @JavascriptInterface
        fun launchCamera() {
            runOnUiThread {
                try {
                    val photo = File(cacheDir, "scan_${System.currentTimeMillis()}.jpg")
                    val uri = FileProvider.getUriForFile(this@MainActivity, "$packageName.fileprovider", photo)
                    pendingPhotoUri = uri
                    takePhotoLauncher.launch(uri)
                } catch (e: Exception) {
                    Toast.makeText(this@MainActivity, "Camera error: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            }
        }

        @JavascriptInterface
        fun uploadUrl(urlStr: String) {
            Thread {
                try {
                    val bytes = BookProcessor.downloadUrlBytes(urlStr)
                    var name = urlStr.substringAfterLast('/').substringBefore('?').ifBlank { "Web_Book.pdf" }
                    if (!name.lowercase().endsWith(".pdf") && !name.lowercase().endsWith(".txt") && !name.lowercase().endsWith(".md")) {
                        name += ".pdf"
                    }
                    val pages = BookProcessor.extractBytesToPages(name, bytes)
                    if (pages.isEmpty()) throw RuntimeException("No readable text found.")
                    val res = db.saveBookPages(name, "Web Link", pages)
                    emitEvent(JSONObject().put("type", "upload_done").put("book", res))
                } catch (e: Exception) {
                    emitEvent(JSONObject().put("type", "toast").put("message", "URL Error: ${e.message}"))
                }
            }.start()
        }

        @JavascriptInterface
        fun askStream(reqId: String, question: String, bookIdsJson: String) {
            Thread {
                val s = db.loadSettings()
                val low = question.lowercase().trim(' ', '!', '?', '.')
                if (low in setOf("hi", "hello", "hey", "selam", "ሰላም", "akkam", "good morning")) {
                    val ans = "### Welcome\nSelam! Ask me anything or tap **Scan Book** to capture a textbook page."
                    emitEvent(JSONObject().put("type", "stream_token").put("reqId", reqId).put("text", ans))
                    rememberTurn(question, ans)
                    emitEvent(JSONObject().put("type", "stream_done").put("reqId", reqId).put("answer", ans).put("citations", JSONArray()).put("meta", "Ready"))
                    return@Thread
                }

                val bArr = JSONArray(bookIdsJson)
                val bookIds = (0 until bArr.length()).map { bArr.getInt(it) }
                emitEvent(JSONObject().put("type", "stream_status").put("reqId", reqId).put("text", "Searching textbooks..."))
                val hits = if (bookIds.isNotEmpty()) db.retrieveTopChunks(normalizeQuery(question), bookIds, 4) else emptyList()
                val cites = JSONArray()
                hits.forEach { cites.put(JSONObject().put("book_id", it.bookId).put("book", it.bookTitle).put("page", it.pageNum)) }

                val (sysP, nq) = buildQaPrompt("Auto (Match Question)", hits, question)

                if (s["run_mode"] == "online") {
                    try {
                        val ans = generateText(s, sysP, nq, 1100)
                        rememberTurn(question, ans)
                        emitEvent(JSONObject().put("type", "stream_token").put("reqId", reqId).put("text", ans))
                        emitEvent(JSONObject().put("type", "stream_done").put("reqId", reqId).put("answer", ans).put("citations", cites).put("meta", "Online AI"))
                    } catch (e: Exception) {
                        emitEvent(JSONObject().put("type", "stream_error").put("reqId", reqId).put("text", e.message ?: "Cloud error"))
                    }
                    return@Thread
                }

                if (!llama.isReady()) {
                    val msg = "Open **Sources & Models** in the left menu and select a Hakim model (or switch to **Online Cloud AI**)."
                    emitEvent(JSONObject().put("type", "stream_token").put("reqId", reqId).put("text", msg))
                    emitEvent(JSONObject().put("type", "stream_done").put("reqId", reqId).put("answer", msg).put("citations", cites).put("meta", "No model"))
                    return@Thread
                }

                val t0 = System.nanoTime()
                val (ans, count) = llama.generateStream(sysP, nq, 320, 0.25f) { tok ->
                    emitEvent(JSONObject().put("type", "stream_token").put("reqId", reqId).put("text", tok))
                }
                val secs = ((System.nanoTime() - t0) / 1e9).coerceAtLeast(0.1)
                val tps = String.format("%.1f", count / secs)
                rememberTurn(nq, ans)
                emitEvent(JSONObject().put("type", "stream_done").put("reqId", reqId).put("answer", ans).put("citations", cites).put("meta", "$count tok • $tps tok/s"))
            }.start()
        }

        @JavascriptInterface
        fun askVision(reqId: String, dataUrl: String, question: String) {
            Thread {
                try {
                    val s = db.loadSettings()
                    val comma = dataUrl.indexOf(',')
                    val mime = if (comma > 0 && dataUrl.startsWith("data:")) dataUrl.substring(5, comma).substringBefore(';') else "image/jpeg"
                    val b64 = if (comma > 0) dataUrl.substring(comma + 1) else dataUrl
                    val sysP = "You are Hakim, the AI assistant in EthioStudy Pro. Follow the user's question as the main guide. Treat extracted textbook text as a reference, not a limit: add relevant general knowledge, reasoning, examples, and context beyond it when useful. Explain this textbook page clearly using ### Overview, ### Detailed Explanation, and ### Key Takeaways with **bold:** terms."

                    if (s["run_mode"] == "online") {
                        val ans = if (s["online_provider"] == "gemini") {
                            CloudAiClient.callGemini(s["gemini_api_key"] ?: "", s["gemini_model"] ?: "gemini-3.1-flash-lite", sysP, question, 2000, b64, mime)
                        } else {
                            CloudAiClient.callOpenAi(s["openai_api_key"] ?: "", s["openai_model"] ?: "gpt-6-luna", sysP, question, b64, mime)
                        }
                        rememberTurn("[Book Photo] $question", ans)
                        emitEvent(JSONObject().put("type", "vision_done").put("reqId", reqId).put("answer", ans).put("meta", "Online Vision"))
                        return@Thread
                    }

                    val bytes = Base64.decode(b64, Base64.DEFAULT)
                    val (ocrText, engineLabel) = rapidOcr.recognizeBytes(bytes)
                    if (ocrText.isBlank()) {
                        emitEvent(JSONObject().put("type", "vision_done").put("reqId", reqId).put("answer", "### Could Not Read Photo Offline\nTry brighter lighting or switch to **Online Cloud AI** (Gemini Vision).").put("meta", engineLabel))
                        return@Thread
                    }
                    if (!llama.isReady()) {
                        emitEvent(JSONObject().put("type", "vision_done").put("reqId", reqId).put("answer", "### Extracted Text ($engineLabel)\n$ocrText\n\n*Select a Hakim model in Sources & Models to explain this text.*").put("meta", engineLabel))
                        return@Thread
                    }
                    val ans = generateText(s, sysP, "EXTRACTED BOOK PHOTO TEXT:\n${ocrText.take(2400)}\n\nQUESTION: $question", 580)
                    rememberTurn("[Book Photo] $question", ans)
                    emitEvent(JSONObject().put("type", "vision_done").put("reqId", reqId).put("answer", ans).put("meta", "$engineLabel + Hakim"))
                } catch (e: Exception) {
                    emitEvent(JSONObject().put("type", "vision_done").put("reqId", reqId).put("answer", "**Error:** ${e.message}").put("meta", "Error"))
                }
            }.start()
        }

        @JavascriptInterface
        fun translateText(reqId: String, text: String, srcLang: String, dstLang: String) {
            Thread {
                try {
                    val s = db.loadSettings()
                    val srcCode = nllb.resolveCode(srcLang, text)
                    val dstCode = nllb.resolveCode(dstLang, "")
                    if (srcCode == dstCode) {
                        emitEvent(JSONObject().put("type", "translate_done").put("reqId", reqId).put("translated", text))
                        return@Thread
                    }
                    if (!nllb.isDownloaded()) {
                        if (s["run_mode"] == "online") {
                            val out = generateText(s, "Translate accurately from $srcLang to $dstLang. Preserve Markdown headings, **bold**, lists, and [p.X] citations.", text, 1400)
                            emitEvent(JSONObject().put("type", "translate_done").put("reqId", reqId).put("translated", out))
                            return@Thread
                        }
                        throw IllegalStateException("Download NLLB-200-distilled-600M in Sources & Models first (628 MB) to translate offline.")
                    }
                    val out = nllb.translateMarkdown(text, srcCode, dstCode)
                    emitEvent(JSONObject().put("type", "translate_done").put("reqId", reqId).put("translated", out))
                } catch (e: Exception) {
                    emitEvent(JSONObject().put("type", "translate_done").put("reqId", reqId).put("error", e.message ?: "Translation failed"))
                }
            }.start()
        }

        @JavascriptInterface
        fun createVisual(reqId: String, topic: String, bookIdsJson: String) {
            Thread {
                val s = db.loadSettings()
                val bArr = JSONArray(bookIdsJson)
                val bookIds = (0 until bArr.length()).map { bArr.getInt(it) }
                val hits = if (bookIds.isNotEmpty()) db.retrieveTopChunks(topic, bookIds, 4) else emptyList()
                val html = if (s["run_mode"] == "offline" && !llama.isReady()) {
                    buildVisualFallback(topic, hits)
                } else {
                    val src = hits.joinToString("\n") { "[${it.bookTitle} p.${it.pageNum}] ${it.content.take(700)}" }
                    val sysP = "Return ONLY a complete self-contained HTML5 document (<!DOCTYPE html>...</html>) with embedded CSS, SVG/Canvas, and vanilla JS. NO markdown prose, NO external CDNs.\n$src"
                    val raw = try { generateText(s, sysP, "Build interactive visual for: $topic", if (s["run_mode"] == "online") 2200 else 1100) } catch (_: Exception) { "" }
                    extractHtmlDocument(raw, topic) ?: buildVisualFallback(topic, hits)
                }
                emitEvent(JSONObject().put("type", "visual_done").put("reqId", reqId).put("title", topic).put("html", html))
            }.start()
        }

        @JavascriptInterface
        fun makeStudioItem(kind: String, topic: String, bookIdsJson: String) {
            Thread {
                try {
                    val s = db.loadSettings()
                    if (s["run_mode"] == "offline" && !llama.isReady()) {
                        emitEvent(JSONObject().put("type", "toast").put("message", "Select a Hakim model or switch to Online AI first."))
                        return@Thread
                    }
                    val bArr = JSONArray(bookIdsJson)
                    val bookIds = (0 until bArr.length()).map { bArr.getInt(it) }
                    val hits = if (bookIds.isNotEmpty()) db.retrieveTopChunks(topic, bookIds, 4) else emptyList()
                    val src = hits.joinToString("\n") { "[${it.bookTitle} p.${it.pageNum}]\n${it.content.take(900)}" }
                    val (title, text) = if (kind == "quiz") {
                        "ESSLCE Quiz: $topic" to generateText(s, "Create 3 Ethiopian ESSLCE MCQs (A-D) with ### Questions and ### Answer Key using **bold** terms.\n$src", "Quiz: $topic", 750)
                    } else {
                        "Study Guide: $topic" to generateText(s, "Create a structured Study Guide (### Key Concepts, ### Definitions, ### Questions) with **bold terms:**.\n$src", "Guide: $topic", 750)
                    }
                    db.addNote(title, text, "text")
                    emitEvent(JSONObject().put("type", "studio_item_done"))
                } catch (e: Exception) {
                    emitEvent(JSONObject().put("type", "toast").put("message", "Error: ${e.message}"))
                }
            }.start()
        }

        @JavascriptInterface
        fun agentRun(reqId: String, question: String, bookIdsJson: String) {
            Thread {
                val s = db.loadSettings()
                val q = question.trim()
                val logs = JSONArray()
                if (q.lowercase().startsWith("/files")) {
                    val res = agent.executeSafeTool("list_dir", JSONObject().put("path", q.drop(6).trim().ifEmpty { "." }))
                    logs.put(JSONObject().put("tool", "list_dir").put("args", JSONObject()).put("result", res))
                    emitEvent(JSONObject().put("type", "agent_done").put("reqId", reqId).put("data", JSONObject().put("answer", "### Workspace Files").put("tool_logs", logs)))
                    return@Thread
                }
                if (s["run_mode"] == "offline" && !llama.isReady()) {
                    emitEvent(JSONObject().put("type", "agent_done").put("reqId", reqId).put("data", JSONObject().put("answer", "Select a Hakim model or switch to Online Cloud AI.").put("tool_logs", logs)))
                    return@Thread
                }
                val bArr = JSONArray(bookIdsJson)
                val bookIds = (0 until bArr.length()).map { bArr.getInt(it) }
                val hits = if (bookIds.isNotEmpty()) db.retrieveTopChunks(q, bookIds, 3) else emptyList()
                val data = agent.runLoop(s, q, "User Request: $q", hits, logs, 0)
                data.optString("answer").takeIf { it.isNotBlank() }?.let { rememberTurn(q, it) }
                emitEvent(JSONObject().put("type", "agent_done").put("reqId", reqId).put("data", data))
            }.start()
        }

        @JavascriptInterface
        fun agentApprove(reqId: String, question: String, tool: String, argsJson: String, trace: String, bookIdsJson: String) {
            Thread {
                val s = db.loadSettings()
                val args = JSONObject(argsJson)
                val res = agent.executeSensitiveTool(tool, args)
                val logs = JSONArray().put(JSONObject().put("tool", tool).put("args", args).put("result", res))
                if (s["run_mode"] == "offline" && !llama.isReady()) {
                    emitEvent(JSONObject().put("type", "agent_done").put("reqId", reqId).put("data", JSONObject().put("answer", "Completed $tool.").put("tool_logs", logs)))
                    return@Thread
                }
                val data = agent.runLoop(s, question, "$trace\n[Approved $tool]\n$res\nContinue or final_answer JSON.", emptyList(), logs, 1)
                emitEvent(JSONObject().put("type", "agent_done").put("reqId", reqId).put("data", data))
            }.start()
        }
    }
}
