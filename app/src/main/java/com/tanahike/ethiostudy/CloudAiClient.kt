package com.tanahike.ethiostudy

import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.TimeUnit

object CloudAiClient {
    private val client = OkHttpClient.Builder()
        .connectTimeout(25, TimeUnit.SECONDS)
        .readTimeout(65, TimeUnit.SECONDS)
        .build()
    private val JSON_MEDIA = "application/json; charset=utf-8".toMediaType()

    fun callGemini(
        apiKey: String,
        modelId: String,
        sysPrompt: String,
        userPrompt: String,
        maxTokens: Int = 2000,
        b64Img: String = "",
        mime: String = "image/jpeg"
    ): String {
        val key = apiKey.trim()
        if (key.isEmpty()) throw IllegalStateException("Google Gemini API key is empty. Add it in Settings.")
        val url = "https://generativelanguage.googleapis.com/v1beta/models/${modelId.trim()}:generateContent"

        val parts = JSONArray().put(JSONObject().put("text", userPrompt))
        if (b64Img.isNotEmpty()) {
            parts.put(JSONObject().put("inlineData", JSONObject().put("mimeType", mime).put("data", b64Img)))
        }
        val payload = JSONObject()
            .put("systemInstruction", JSONObject().put("parts", JSONArray().put(JSONObject().put("text", sysPrompt))))
            .put("contents", JSONArray().put(JSONObject().put("role", "user").put("parts", parts)))
            .put("generationConfig", JSONObject().put("temperature", 0.25).put("maxOutputTokens", maxTokens))

        val req = Request.Builder()
            .url(url)
            .addHeader("x-goog-api-key", key)
            .post(payload.toString().toRequestBody(JSON_MEDIA))
            .build()

        client.newCall(req).execute().use { resp ->
            val body = resp.body?.string() ?: ""
            if (!resp.isSuccessful) throw RuntimeException("Gemini Error (${resp.code}): ${body.take(300)}")
            val data = JSONObject(body)
            val cands = data.optJSONArray("candidates") ?: return "(Empty response)"
            val pArr = cands.optJSONObject(0)?.optJSONObject("content")?.optJSONArray("parts") ?: return "(Empty response)"
            val sb = StringBuilder()
            for (i in 0 until pArr.length()) sb.append(pArr.optJSONObject(i)?.optString("text", "") ?: "")
            return sb.toString().trim().ifEmpty { "(Empty response)" }
        }
    }

    fun callOpenAi(
        apiKey: String,
        modelId: String,
        sysPrompt: String,
        userPrompt: String,
        b64Img: String = "",
        mime: String = "image/jpeg"
    ): String {
        val key = apiKey.trim()
        if (key.isEmpty()) throw IllegalStateException("OpenAI API key is empty. Add it in Settings.")
        val payload = JSONObject()
            .put("model", modelId.trim())
            .put("instructions", sysPrompt)

        if (b64Img.isNotEmpty()) {
            val content = JSONArray()
                .put(JSONObject().put("type", "input_text").put("text", userPrompt))
                .put(JSONObject().put("type", "input_image").put("image_url", "data:$mime;base64,$b64Img"))
            payload.put("input", JSONArray().put(JSONObject().put("role", "user").put("content", content)))
        } else {
            payload.put("input", userPrompt)
        }

        val req = Request.Builder()
            .url("https://api.openai.com/v1/responses")
            .addHeader("Authorization", "Bearer $key")
            .post(payload.toString().toRequestBody(JSON_MEDIA))
            .build()

        client.newCall(req).execute().use { resp ->
            val body = resp.body?.string() ?: ""
            if (!resp.isSuccessful) throw RuntimeException("OpenAI Error (${resp.code}): ${body.take(300)}")
            val data = JSONObject(body)
            val sb = StringBuilder()
            val outArr = data.optJSONArray("output")
            if (outArr != null) {
                for (i in 0 until outArr.length()) {
                    val item = outArr.optJSONObject(i) ?: continue
                    if (item.optString("type") == "message") {
                        val content = item.optJSONArray("content") ?: continue
                        for (j in 0 until content.length()) {
                            val c = content.optJSONObject(j) ?: continue
                            if (c.optString("type") == "output_text") sb.append(c.optString("text", ""))
                        }
                    }
                }
            }
            return sb.toString().trim().ifEmpty { data.optString("output_text", "").trim().ifEmpty { "(Empty response)" } }
        }
    }
}
