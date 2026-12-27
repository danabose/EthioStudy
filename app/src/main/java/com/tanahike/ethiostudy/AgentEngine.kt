package com.tanahike.ethiostudy

import android.content.Context
import android.content.Intent
import android.net.Uri
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.URLEncoder

class AgentEngine(
    private val context: Context,
    private val generateFn: (Map<String, String>, String, String, Int) -> String
) {
    val workspaceDir = File(context.filesDir, "study_workspace").apply { mkdirs() }

    private fun resolveSafePath(raw: String): File {
        val cleaned = raw.trim().ifEmpty { "." }
        val target = File(workspaceDir, cleaned).canonicalFile
        val root = workspaceDir.canonicalFile
        if (target != root && !target.path.startsWith(root.path + File.separator)) {
            return root
        }
        return target
    }

    fun executeSafeTool(tool: String, args: JSONObject): String {
        return when (tool) {
            "browser_open", "open_chrome" -> {
                var url = args.optString("url", "").trim()
                val query = args.optString("search_query", "").trim()
                if (url.isEmpty() && query.isNotEmpty()) {
                    url = "https://www.google.com/search?q=" + URLEncoder.encode(query, "UTF-8")
                } else if (url.isNotEmpty() && !url.startsWith("http://") && !url.startsWith("https://")) {
                    url = if ("." in url && " " !in url) "https://$url" else "https://www.google.com/search?q=" + URLEncoder.encode(url, "UTF-8")
                }
                if (url.isEmpty()) url = "https://www.google.com"
                openExternalUrl(url)
                "Opened in browser: $url"
            }
            "youtube_search" -> {
                val q = args.optString("query", args.optString("text", "Ethiopian Grade 12")).trim()
                val url = "https://www.youtube.com/results?search_query=" + URLEncoder.encode(q, "UTF-8")
                openExternalUrl(url)
                "Opened YouTube search: $q"
            }
            "list_dir" -> {
                val dir = resolveSafePath(args.optString("path", "."))
                if (!dir.isDirectory) return "Directory not found: ${dir.name}"
                val items = dir.listFiles()?.sortedWith(compareBy({ !it.isDirectory }, { it.name.lowercase() }))?.take(80)
                    ?.joinToString("\n") { f -> if (f.isDirectory) "[DIR] ${f.name}" else "[FILE ${f.length()}B] ${f.name}" }
                "Workspace (${dir.name}):\n${if (items.isNullOrEmpty()) "(empty)" else items}"
            }
            "search_files" -> {
                val pat = args.optString("query", "").lowercase().trim()
                val matches = workspaceDir.walkTopDown().maxDepth(3)
                    .filter { it != workspaceDir && it.name.lowercase().contains(pat) }
                    .take(35)
                    .map { (if (it.isDirectory) "[DIR] " else "[FILE] ") + it.relativeTo(workspaceDir).path }
                    .toList()
                "Search '$pat':\n${if (matches.isEmpty()) "No matches." else matches.joinToString("\n")}"
            }
            "read_file" -> {
                val f = resolveSafePath(args.optString("path", ""))
                if (!f.isFile) return "File not found."
                if (f.extension.equals("pdf", ignoreCase = true)) {
                    BookProcessor.extractBytesToPages(f.name, f.readBytes()).take(6)
                        .joinToString("\n\n") { "[p.${it.first}] ${it.second}" }.take(6000)
                } else {
                    f.readText(Charsets.UTF_8).take(6000)
                }
            }
            else -> "Unknown tool: $tool"
        }
    }

    fun executeSensitiveTool(tool: String, args: JSONObject): String {
        return when (tool) {
            "write_file" -> {
                val f = resolveSafePath(args.optString("path", "note.txt"))
                val content = args.optString("content", "")
                f.parentFile?.mkdirs()
                f.writeText(content, Charsets.UTF_8)
                "Wrote ${content.length} chars to ${f.relativeTo(workspaceDir).path}"
            }
            "delete_file", "delete_path" -> {
                val f = resolveSafePath(args.optString("path", ""))
                if (f == workspaceDir.canonicalFile || !f.exists()) return "Blocked or missing."
                val name = f.relativeTo(workspaceDir).path
                if (f.isDirectory) f.deleteRecursively() else f.delete()
                "Deleted: $name"
            }
            else -> "Unsupported tool on Android."
        }
    }

    private fun openExternalUrl(url: String) {
        val intent = Intent(Intent.ACTION_VIEW, Uri.parse(url)).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
    }

    private fun extractJsonAction(text: String): JSONObject? {
        val s = text.indexOf('{')
        val e = text.lastIndexOf('}')
        if (s == -1 || e <= s) return null
        return try {
            val obj = JSONObject(text.substring(s, e + 1))
            if (obj.has("tool")) obj else null
        } catch (_: Exception) {
            null
        }
    }

    fun runLoop(
        settings: Map<String, String>,
        origQ: String,
        initHistory: String,
        hits: List<ChunkHit>,
        logs: JSONArray,
        startStep: Int = 0
    ): JSONObject {
        val cites = JSONArray()
        hits.forEach { cites.put(JSONObject().put("book_id", it.bookId).put("book", it.bookTitle).put("page", it.pageNum)) }
        val bookCtx = if (hits.isNotEmpty()) hits.joinToString("\n") { "[${it.bookTitle} p.${it.pageNum}]: ${it.content.take(450)}" } else "(none)"

        val sysP = """
            You are Hakim, the EthioStudy Pro Android assistant. Study Workspace: ${workspaceDir.name}
            Reply with ONE JSON tool call: browser_open, youtube_search, search_files, list_dir, read_file, write_file, delete_path, or final_answer ({"tool":"final_answer","args":{"answer":"### Title\n..."}}).
            For YouTube videos: call {"tool":"youtube_search","args":{"query":"..."}} then call final_answer.
            Context:
            $bookCtx
        """.trimIndent()

        var history = initHistory
        for (step in startStep until 6) {
            val raw = generateFn(settings, sysP, history, 700)
            val act = extractJsonAction(raw)
            if (act == null) {
                return JSONObject().put("answer", raw).put("tool_logs", logs).put("citations", cites)
            }
            val tool = act.optString("tool")
            val args = act.optJSONObject("args") ?: JSONObject()
            if (tool == "final_answer") {
                return JSONObject().put("answer", args.optString("answer", raw)).put("tool_logs", logs).put("citations", cites)
            }
            if (tool in setOf("write_file", "delete_file", "delete_path")) {
                val cleanTool = if ("delete" in tool) "delete_path" else tool
                return JSONObject()
                    .put("pending_approval", JSONObject().put("tool", cleanTool).put("args", args))
                    .put("tool_logs", logs)
                    .put("history_trace", history)
            }
            val res = executeSafeTool(tool, args)
            logs.put(JSONObject().put("tool", tool).put("args", args).put("result", res))
            history += "\n\n[Executed $tool $args]\nObservation:\n$res\nContinue or call final_answer JSON."
        }
        return JSONObject().put("answer", "### Done\nCompleted agent steps.").put("tool_logs", logs).put("citations", cites)
    }
}
