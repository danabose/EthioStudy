package com.tanahike.ethiostudy

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.text.Normalizer
import java.util.concurrent.atomic.AtomicBoolean

class NllbTranslator(private val context: Context) {

    val modelDir = File(context.filesDir, "models_cache/nllb_600m_mobile").apply { mkdirs() }
    private val env by lazy { OrtEnvironment.getEnvironment() }

    private var encSession: OrtSession? = null
    private var decSession: OrtSession? = null
    private var vocabMap: HashMap<String, Int>? = null
    private var idToToken: Array<String>? = null
    private var mergeRanks: HashMap<String, Int>? = null
    private var langToId: HashMap<String, Int>? = null

    @Volatile var downloading = false
    @Volatile var lastError = ""
    @Volatile var progress = DownloadProgress(totalMb = 627.7)
    val cancelFlag = AtomicBoolean(false)

    private val ethiopicRe = Regex("[\\u1200-\\u137F]")

    fun isDownloaded(): Boolean =
        ModelRegistry.NLLB_FILES.all {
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
                    ModelRegistry.NLLB_FILES,
                    ModelRegistry.NLLB_TOTAL_BYTES,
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

    fun resolveCode(uiLang: String, sample: String = ""): String {
        ModelRegistry.NLLB_LANG_CODES[uiLang]?.let { return it }
        val low = uiLang.lowercase()
        return when {
            "amharic" in low || "አማርኛ" in low -> "amh_Ethi"
            "oromo" in low -> "gaz_Latn"
            "tigr" in low || "ትግርኛ" in low -> "tir_Ethi"
            "somal" in low -> "som_Latn"
            "arab" in low -> "arb_Arab"
            "french" in low -> "fra_Latn"
            "swahil" in low -> "swh_Latn"
            "span" in low -> "spa_Latn"
            ethiopicRe.containsMatchIn(sample) -> "amh_Ethi"
            else -> "eng_Latn"
        }
    }

    @Synchronized
    fun ensureLoaded() {
        if (encSession != null && decSession != null && vocabMap != null) return
        if (!isDownloaded()) throw IllegalStateException("NLLB-200 translator not downloaded yet.")

        val tokJson = JSONObject(File(modelDir, "tokenizer.json").readText(Charsets.UTF_8))
        val modelObj = tokJson.getJSONObject("model")
        val vocabArr = modelObj.optJSONArray("vocab")
        val vMap = HashMap<String, Int>(260_000)
        val idList = HashMap<Int, String>(260_000)

        if (vocabArr != null) {
            for (i in 0 until vocabArr.length()) {
                val entry = vocabArr.getJSONArray(i)
                val tok = entry.getString(0)
                vMap[tok] = i
                idList[i] = tok
            }
        } else {
            val vocabObj = modelObj.getJSONObject("vocab")
            val keys = vocabObj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                val id = vocabObj.getInt(k)
                vMap[k] = id
                idList[id] = k
            }
        }

        val lMap = HashMap<String, Int>()
        val added = tokJson.optJSONArray("added_tokens")
        if (added != null) {
            for (i in 0 until added.length()) {
                val item = added.getJSONObject(i)
                val content = item.getString("content")
                val id = item.getInt("id")
                vMap[content] = id
                idList[id] = content
                if (content.contains("_")) lMap[content] = id
            }
        }

        val mRanks = HashMap<String, Int>()
        val merges = modelObj.optJSONArray("merges")
        if (merges != null) {
            for (i in 0 until merges.length()) {
                val item = merges.get(i)
                val pairStr = if (item is org.json.JSONArray) "${item.getString(0)} ${item.getString(1)}" else item.toString()
                mRanks[pairStr] = i
            }
        }

        val maxId = (idList.keys.maxOrNull() ?: 256205) + 1
        val revArr = Array(maxId) { idList[it] ?: "" }

        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        encSession = env.createSession(File(modelDir, "encoder.onnx").absolutePath, opts)
        decSession = env.createSession(File(modelDir, "decoder.onnx").absolutePath, opts)

        vocabMap = vMap
        idToToken = revArr
        mergeRanks = mRanks
        langToId = lMap
    }

    private fun encodeText(text: String, srcCode: String): LongArray {
        val vMap = vocabMap!!
        val lMap = langToId!!
        val ranks = mergeRanks!!
        val norm = Normalizer.normalize(text.trim(), Normalizer.Form.NFKC)
            .replace(Regex("\\s+"), " ")
        if (norm.isEmpty()) return longArrayOf()

        val ids = ArrayList<Long>(128)
        ids.add((lMap[srcCode] ?: vMap[srcCode] ?: 256047).toLong())

        val unkId = (vMap["<unk>"] ?: 3).toLong()
        val words = norm.split(" ")
        for (w in words) {
            if (w.isEmpty()) continue
            val metaspaceWord = "\u2581$w"
            if (ranks.isNotEmpty()) {
                val syms = metaspaceWord.map { it.toString() }.toMutableList()
                while (syms.size > 1) {
                    var bestRank = Int.MAX_VALUE
                    var bestIdx = -1
                    for (i in 0 until syms.size - 1) {
                        val r = ranks["${syms[i]} ${syms[i + 1]}"]
                        if (r != null && r < bestRank) {
                            bestRank = r
                            bestIdx = i
                        }
                    }
                    if (bestIdx == -1) break
                    syms[bestIdx] = syms[bestIdx] + syms[bestIdx + 1]
                    syms.removeAt(bestIdx + 1)
                }
                for (s in syms) ids.add((vMap[s] ?: unkId.toInt()).toLong())
            } else {
                // Unigram greedy longest-match fallback
                var pos = 0
                while (pos < metaspaceWord.length) {
                    var foundId: Int? = null
                    var end = minOf(metaspaceWord.length, pos + 24)
                    while (end > pos) {
                        val sub = metaspaceWord.substring(pos, end)
                        val id = vMap[sub]
                        if (id != null) {
                            foundId = id
                            break
                        }
                        end--
                    }
                    if (foundId != null) {
                        ids.add(foundId.toLong())
                        pos = end
                    } else {
                        ids.add(unkId)
                        pos++
                    }
                }
            }
        }
        ids.add(2L) // </s>
        return ids.toLongArray()
    }

    @Synchronized
    fun translateSentence(text: String, srcCode: String, tgtCode: String): String {
        val clean = text.trim()
        if (clean.isEmpty() || srcCode == tgtCode) return text
        ensureLoaded()

        val enc = encSession!!
        val dec = decSession!!
        val lMap = langToId!!
        val vMap = vocabMap!!
        val rev = idToToken!!

        val inputIds = encodeText(clean, srcCode)
        if (inputIds.isEmpty()) return text
        val srcLen = inputIds.size.toLong()
        val attnMask = LongArray(inputIds.size) { 1L }

        val encInputs = mapOf(
            "input_ids" to OnnxTensor.createTensor(env, LongBuffer.wrap(inputIds), longArrayOf(1, srcLen)),
            "attention_mask" to OnnxTensor.createTensor(env, LongBuffer.wrap(attnMask), longArrayOf(1, srcLen))
        )
        val encOut = enc.run(encInputs)
        encInputs.values.forEach { it.close() }

        val encoderHiddenTensor = encOut[0] as OnnxTensor
        val tgtLangId = (lMap[tgtCode] ?: vMap[tgtCode] ?: 256006).toLong()

        // Step 0: [2 (EOS/BOS), tgtLangId], Step 1+: [lastToken]
        val decInfo = dec.inputInfo
        val pastNames = decInfo.keys.filter { it.startsWith("past_key_values.") }.sorted()
        val pastTensors = HashMap<String, OnnxTensor>()
        for (pName in pastNames) {
            val ti = decInfo[pName]?.info as? TensorInfo
            val shape = ti?.shape ?: longArrayOf(1, 16, 0, 64)
            val initShape = longArrayOf(1L, if (shape.size > 1 && shape[1] > 0) shape[1] else 16L, 0L, if (shape.size > 3 && shape[3] > 0) shape[3] else 64L)
            pastTensors[pName] = OnnxTensor.createTensor(env, FloatBuffer.allocate(0), initShape)
        }

        val encMaskTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(attnMask), longArrayOf(1, srcLen))
        val outTokens = ArrayList<Int>(64)

        var stepIds = longArrayOf(2L, tgtLangId)
        val maxGen = minOf(220, inputIds.size * 3 + 24)

        try {
            for (step in 0 until maxGen) {
                val idTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(stepIds), longArrayOf(1, stepIds.size.toLong()))
                val useCacheBuf = ByteBuffer.allocateDirect(1).order(ByteOrder.nativeOrder()).apply {
                    put(if (step == 0) 0.toByte() else 1.toByte())
                    rewind()
                }
                val useCacheTensor = OnnxTensor.createTensor(env, useCacheBuf, longArrayOf(1))

                val feed = HashMap<String, OnnxTensor>()
                feed["input_ids"] = idTensor
                feed["encoder_hidden_states"] = encoderHiddenTensor
                feed["encoder_attention_mask"] = encMaskTensor
                if (decInfo.containsKey("use_cache_branch")) feed["use_cache_branch"] = useCacheTensor
                feed.putAll(pastTensors)

                val decOut = dec.run(feed)
                idTensor.close()
                useCacheTensor.close()

                val nextToken = extractNextToken(decOut[0].value)

                // Update KV cache tensors for next decoding step
                val outNames = dec.outputNames.toList()
                for (i in 1 until outNames.size) {
                    val oName = outNames[i]
                    val pastKey = oName.replaceFirst("present.", "past_key_values.")
                    if (pastKey in pastNames) {
                        val isEncoderKv = pastKey.contains(".encoder.")
                        if (step == 0 || !isEncoderKv) {
                            val newTensor = decOut[i] as? OnnxTensor
                            if (newTensor != null) {
                                // Copy into standalone float tensor before closing decOut
                                val info = newTensor.info as TensorInfo
                                val fb = newTensor.floatBuffer
                                val arr = FloatArray(fb.remaining())
                                fb.get(arr)
                                pastTensors[pastKey]?.close()
                                pastTensors[pastKey] = OnnxTensor.createTensor(env, FloatBuffer.wrap(arr), info.shape)
                            }
                        }
                    }
                }
                decOut.close()

                if (nextToken == 2L || nextToken <= 0L) break
                outTokens.add(nextToken.toInt())
                stepIds = longArrayOf(nextToken)
            }
        } finally {
            pastTensors.values.forEach { it.close() }
            encMaskTensor.close()
            encOut.close()
        }

        val sb = StringBuilder()
        for (tid in outTokens) {
            if (tid in rev.indices) {
                val p = rev[tid]
                if (p != "</s>" && p != "<pad>" && p != "<s>" && !lMap.containsKey(p)) {
                    sb.append(p)
                }
            }
        }
        return sb.toString().replace('\u2581', ' ').replace(Regex("\\s+"), " ").trim()
    }

    private fun extractNextToken(raw: Any?): Long {
        if (raw is Array<*>) {
            val row = raw[0] as? LongArray ?: return 2L
            return row.lastOrNull() ?: 2L
        }
        if (raw is LongArray) return raw.lastOrNull() ?: 2L
        return 2L
    }

    private val citeRe = Regex("\\[[^\\]]*p\\.\\d+[^\\]]*\\]")
    private val linePrefixRe = Regex("^(\\s*(?:#{1,4}|[-*•]|\\d+\\.|>)\\s+)(.*)$")
    private val boldStartRe = Regex("^\\*\\*([^*]+?)\\*\\*(\\s*[:：\\-]?\\s*)(.*)$")

    private fun translatePreservingCites(text: String, srcCode: String, tgtCode: String): String {
        val cites = citeRe.findAll(text).map { it.value }.toList()
        var tmp = text
        cites.forEachIndexed { i, c -> tmp = tmp.replace(c, "__C${i}__") }
        var out = translateSentence(tmp, srcCode, tgtCode)
        cites.forEachIndexed { i, c -> out = out.replace("__C${i}__", c) }
        return out
    }

    fun translateMarkdown(mdText: String, srcCode: String, tgtCode: String): String {
        val out = StringBuilder()
        for (line in mdText.lines()) {
            if (line.isBlank()) {
                out.append('\n')
                continue
            }
            val pm = linePrefixRe.find(line)
            val prefix = pm?.groupValues?.get(1) ?: ""
            val body = pm?.groupValues?.get(2) ?: line

            if (prefix.trimStart().startsWith("#")) {
                val cleanTitle = body.replace("*", "").trim()
                out.append(prefix).append(translatePreservingCites(cleanTitle, srcCode, tgtCode).replace("*", "").trim()).append('\n')
                continue
            }
            val bm = boldStartRe.find(body)
            if (bm != null) {
                val trTerm = translatePreservingCites(bm.groupValues[1], srcCode, tgtCode).replace("*", "").trim()
                val sep = bm.groupValues[2].ifBlank { ": " }
                val rest = bm.groupValues[3]
                val trRest = if (rest.isNotBlank()) translatePreservingCites(rest, srcCode, tgtCode) else ""
                out.append("$prefix**$trTerm**$sep$trRest\n")
                continue
            }
            out.append(prefix).append(translatePreservingCites(body.replace("**", ""), srcCode, tgtCode)).append('\n')
        }
        return out.toString().trim()
    }
}
