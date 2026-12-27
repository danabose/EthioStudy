package com.tanahike.ethiostudy

data class DownloadFile(
    val filename: String,
    val url: String,
    val approxBytes: Long,
    val minValidBytes: Long = 1_000L
)

data class HakimModelSpec(
    val key: String,
    val name: String,
    val persona: String,
    val filename: String,
    val url: String,
    val sizeLabel: String,
    val approxBytes: Long,
    val isThinker: Boolean = false
)

object ModelRegistry {
    val HAKIM_MODELS = listOf(
        HakimModelSpec(
            key = "hakim-0.5b",
            name = "1. Hakim (0.5B) - Fast",
            persona = "Lightning Mode (0.5B) - Ultra-fast phone CPU typing",
            filename = "qwen2.5-0.5b-instruct-q4_k_m.gguf",
            url = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
            sizeLabel = "~400 MB",
            approxBytes = 400_000_000L
        ),
        HakimModelSpec(
            key = "hakim-0.6b",
            name = "2. Hakim (0.6B) - Think",
            persona = "Deep Thinker (0.6B) - Step-by-step reasoning accordion",
            filename = "Qwen3-0.6B-Q4_K_M.gguf",
            url = "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            sizeLabel = "~409 MB",
            approxBytes = 410_000_000L,
            isThinker = true
        ),
        HakimModelSpec(
            key = "hakim-1.5b",
            name = "3. Hakim (1.5B) - Balanced",
            persona = "Balanced Scholar (1.5B) - Strong textbook & NLLB bridge",
            filename = "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            url = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
            sizeLabel = "~1.0 GB",
            approxBytes = 1_050_000_000L
        ),
        HakimModelSpec(
            key = "hakim-3b",
            name = "4. Hakim (3B) - Pro",
            persona = "Pro Mode (3B) - Deepest local reasoning & HTML visuals",
            filename = "qwen2.5-3b-instruct-q4_k_m.gguf",
            url = "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
            sizeLabel = "~2.0 GB",
            approxBytes = 2_050_000_000L
        )
    )

    private const val NLLB_BASE = "https://huggingface.co/ADPer/nllb-200-distilled-600M-mobile/resolve/main/"
    val NLLB_FILES = listOf(
        DownloadFile("encoder.onnx", "${NLLB_BASE}encoder.onnx", 4_590_467L, 100_000L),
        DownloadFile("encoder.bin", "${NLLB_BASE}encoder.bin", 155_353_088L, 50_000_000L),
        DownloadFile("decoder.onnx", "${NLLB_BASE}decoder.onnx", 10_115_640L, 100_000L),
        DownloadFile("decoder.bin", "${NLLB_BASE}decoder.bin", 208_437_248L, 50_000_000L),
        DownloadFile("shared.bin", "${NLLB_BASE}shared.bin", 262_354_944L, 50_000_000L),
        DownloadFile("tokenizer.json", "${NLLB_BASE}tokenizer.json", 17_331_224L, 1_000_000L)
    )
    val NLLB_TOTAL_BYTES = NLLB_FILES.sumOf { it.approxBytes }

    private const val OCR_BASE = "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/"
    val RAPID_OCR_FILES = listOf(
        DownloadFile("det.onnx", "${OCR_BASE}detection/v3/det.onnx", 2_350_000L, 500_000L),
        DownloadFile("rec.onnx", "${OCR_BASE}languages/english/rec.onnx", 7_830_000L, 1_000_000L),
        DownloadFile("dict.txt", "${OCR_BASE}languages/english/dict.txt", 1_000L, 50L)
    )
    val RAPID_OCR_TOTAL_BYTES = RAPID_OCR_FILES.sumOf { it.approxBytes }

    val NLLB_LANG_CODES = mapOf(
        "English" to "eng_Latn",
        "Amharic (አማርኛ)" to "amh_Ethi",
        "Afaan Oromo" to "gaz_Latn",
        "Tigrigna (ትግርኛ)" to "tir_Ethi",
        "Somali (Af-Soomaali)" to "som_Latn",
        "Arabic" to "arb_Arab",
        "French" to "fra_Latn",
        "Swahili" to "swh_Latn",
        "Spanish" to "spa_Latn"
    )

    fun findHakim(key: String): HakimModelSpec? = HAKIM_MODELS.firstOrNull { it.key == key }
}
