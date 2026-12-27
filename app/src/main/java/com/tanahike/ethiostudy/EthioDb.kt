package com.tanahike.ethiostudy

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.ln

data class ChunkHit(
    val bookId: Int,
    val bookTitle: String,
    val pageNum: Int,
    val content: String
)

class EthioDb(context: Context) : SQLiteOpenHelper(context, "ethio_study.db", null, 1) {

    companion object {
        val DEFAULT_SETTINGS = linkedMapOf(
            "theme" to "notebooklm",
            "offline_theme" to "notebooklm",
            "ui_language" to "en",
            "language" to "Amharic (አማርኛ)",
            "run_mode" to "offline",
            "online_provider" to "gemini",
            "gemini_model" to "gemini-3.1-flash-lite",
            "openai_model" to "gpt-6-luna",
            "online_grounding" to "hybrid",
            "agentic_mode" to "on",
            "gemini_api_key" to "",
            "openai_api_key" to ""
        )
        private val TOKEN_RE = Regex("[\\p{L}\\p{N}_\\u1200-\\u137F]+")
        private val UNIT_RE = Regex("\\b(?:unit|chapter)\\s+(\\d{1,2})\\b", RegexOption.IGNORE_CASE)
    }

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("""
            CREATE TABLE IF NOT EXISTS books (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                source_type TEXT NOT NULL,
                pages_count INTEGER NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """.trimIndent())
        db.execSQL("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                book_id INTEGER NOT NULL,
                page_num INTEGER NOT NULL,
                content TEXT NOT NULL,
                FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE
            )
        """.trimIndent())
        db.execSQL("""
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                note_type TEXT DEFAULT 'text',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """.trimIndent())
        db.execSQL("""
            CREATE TABLE IF NOT EXISTS settings (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            )
        """.trimIndent())
        DEFAULT_SETTINGS.forEach { (k, v) ->
            val cv = ContentValues().apply { put("k", k); put("v", v) }
            db.insertWithOnConflict("settings", null, cv, SQLiteDatabase.CONFLICT_IGNORE)
        }
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        onCreate(db)
    }

    fun loadSettings(): MutableMap<String, String> {
        val out = DEFAULT_SETTINGS.toMutableMap()
        readableDatabase.rawQuery("SELECT k, v FROM settings", null).use { c ->
            while (c.moveToNext()) out[c.getString(0)] = c.getString(1)
        }
        return out
    }

    fun saveSetting(k: String, v: String) {
        if (!DEFAULT_SETTINGS.containsKey(k)) return
        val cv = ContentValues().apply { put("k", k); put("v", v) }
        writableDatabase.insertWithOnConflict("settings", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
    }

    fun saveBookPages(title: String, sourceType: String, pages: List<Pair<Int, String>>): JSONObject {
        val db = writableDatabase
        db.beginTransaction()
        try {
            val bv = ContentValues().apply {
                put("title", title)
                put("source_type", sourceType)
                put("pages_count", pages.size)
            }
            val bid = db.insertOrThrow("books", null, bv)
            for ((pNum, text) in pages) {
                val cv = ContentValues().apply {
                    put("book_id", bid)
                    put("page_num", pNum)
                    put("content", text)
                }
                db.insert("chunks", null, cv)
            }
            db.setTransactionSuccessful()
            return JSONObject().put("id", bid).put("title", title).put("pages_count", pages.size)
        } finally {
            db.endTransaction()
        }
    }

    fun listSources(): JSONArray {
        val arr = JSONArray()
        readableDatabase.rawQuery("SELECT id, title, source_type, pages_count FROM books ORDER BY id DESC", null).use { c ->
            while (c.moveToNext()) {
                arr.put(JSONObject()
                    .put("id", c.getInt(0))
                    .put("title", c.getString(1))
                    .put("source_type", c.getString(2))
                    .put("pages_count", c.getInt(3)))
            }
        }
        return arr
    }

    fun deleteSource(bookId: Int) {
        writableDatabase.delete("chunks", "book_id=?", arrayOf(bookId.toString()))
        writableDatabase.delete("books", "id=?", arrayOf(bookId.toString()))
    }

    fun getPage(bookId: Int, pageNum: Int): JSONObject? {
        val sql = "SELECT b.title, c.page_num, c.content FROM chunks c JOIN books b ON b.id=c.book_id WHERE c.book_id=? AND c.page_num=? LIMIT 1"
        readableDatabase.rawQuery(sql, arrayOf(bookId.toString(), pageNum.toString())).use { c ->
            if (c.moveToFirst()) {
                return JSONObject()
                    .put("title", c.getString(0))
                    .put("page_num", c.getInt(1))
                    .put("content", c.getString(2))
            }
        }
        return null
    }

    fun getPagesIndexedCount(): Int {
        readableDatabase.rawQuery("SELECT COUNT(*) FROM chunks", null).use { c ->
            return if (c.moveToFirst()) c.getInt(0) else 0
        }
    }

    fun listNotes(): JSONArray {
        val arr = JSONArray()
        readableDatabase.rawQuery(
            "SELECT id, title, content, COALESCE(note_type, 'text'), created_at FROM notes ORDER BY id DESC",
            null
        ).use { c ->
            while (c.moveToNext()) {
                arr.put(JSONObject()
                    .put("id", c.getInt(0))
                    .put("title", c.getString(1))
                    .put("content", c.getString(2))
                    .put("note_type", c.getString(3))
                    .put("created_at", c.getString(4)))
            }
        }
        return arr
    }

    fun addNote(title: String, content: String, noteType: String = "text"): Long {
        val cv = ContentValues().apply {
            put("title", title)
            put("content", content)
            put("note_type", noteType)
        }
        return writableDatabase.insert("notes", null, cv)
    }

    fun deleteNote(noteId: Int) {
        writableDatabase.delete("notes", "id=?", arrayOf(noteId.toString()))
    }

    fun exportNotesMarkdown(): String {
        val sb = StringBuilder("# EthioStudy Pro - Study Notes\n_Daniel Aschalew - Tanahike School_\n\n")
        val arr = listNotes()
        val fence = "```"
        for (i in 0 until arr.length()) {
            val n = arr.getJSONObject(i)
            sb.append("## ").append(n.getString("title")).append("\n")
            sb.append("_").append(n.getString("created_at")).append("_\n\n")
            if (n.getString("note_type") == "visual") {
                sb.append(fence).append("html\n").append(n.getString("content")).append("\n").append(fence).append("\n\n---\n\n")
            } else {
                sb.append(n.getString("content")).append("\n\n---\n\n")
            }
        }
        return sb.toString()
    }

    private fun tokenize(text: String): List<String> =
        TOKEN_RE.findAll(text.lowercase()).map { it.value }.toList()

    fun retrieveTopChunks(query: String, bookIds: List<Int>, k: Int = 4): List<ChunkHit> {
        if (bookIds.isEmpty()) return emptyList()
        val qTokens = tokenize(query)
        if (qTokens.isEmpty()) return emptyList()

        val placeholders = bookIds.joinToString(",") { "?" }
        val args = bookIds.map { it.toString() }.toTypedArray()
        val docs = mutableListOf<ChunkHit>()
        val sql = "SELECT c.book_id, b.title, c.page_num, c.content FROM chunks c JOIN books b ON b.id=c.book_id WHERE c.book_id IN ($placeholders)"
        readableDatabase.rawQuery(sql, args).use { c ->
            while (c.moveToNext()) {
                docs.add(ChunkHit(c.getInt(0), c.getString(1), c.getInt(2), c.getString(3)))
            }
        }
        if (docs.isEmpty()) return emptyList()

        val tokenizedDocs = docs.map { tokenize(it.content) }
        val avgLen = tokenizedDocs.map { it.size }.average().coerceAtLeast(1.0)
        val nDocs = docs.size.toDouble()
        val df = HashMap<String, Int>()
        val docFreqs = tokenizedDocs.map { toks ->
            val counts = HashMap<String, Int>()
            toks.forEach { t -> counts[t] = (counts[t] ?: 0) + 1 }
            counts.keys.forEach { t -> df[t] = (df[t] ?: 0) + 1 }
            counts
        }

        val unitNum = UNIT_RE.find(query)?.groupValues?.get(1)
        val unitRegex = unitNum?.let { Regex("\\b(?:unit|chapter)\\s+$it\\b", RegexOption.IGNORE_CASE) }

        val k1 = 1.5
        val b = 0.75
        val scored = docs.indices.map { i ->
            val counts = docFreqs[i]
            val dl = tokenizedDocs[i].size.toDouble()
            var score = 0.0
            for (qt in qTokens) {
                val tf = counts[qt]?.toDouble() ?: continue
                val docCount = df[qt] ?: 0
                val idf = ln(((nDocs - docCount + 0.5) / (docCount + 0.5)) + 1.0)
                score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgLen)))
            }
            if (unitRegex != null) {
                val txt = docs[i].content
                score += when {
                    unitRegex.containsMatchIn(txt.take(500)) -> 12.0
                    unitRegex.containsMatchIn(txt) -> 4.0
                    else -> 0.0
                }
            }
            i to score
        }

        return scored
            .filter { it.second > 0.1 }
            .sortedByDescending { it.second }
            .take(k)
            .map { docs[it.first] }
    }
}
