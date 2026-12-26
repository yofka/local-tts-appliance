package com.wearai.localtts.server.engine

import com.google.android.gms.tasks.Task
import com.google.mlkit.nl.languageid.LanguageIdentification
import com.google.mlkit.nl.languageid.LanguageIdentificationOptions
import com.google.mlkit.nl.languageid.LanguageIdentifier
import kotlinx.coroutines.suspendCancellableCoroutine
import java.text.Normalizer
import java.util.Locale
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

data class LanguageDetectionResult(
    val language: String,
    val source: String,
    val confidence: Float = 1.0f,
)

interface TextLanguageDetector {
    suspend fun detect(text: String): LanguageDetectionResult
    fun close() {}
}

object LanguageTagNormalizer {
    /**
     * Normalizes an explicit language tag from a client request.
     * Returns `null` when the request omitted a language or requested `"auto"`.
     */
    fun normalizeExplicit(raw: String?): String? {
        val cleaned = raw?.trim()?.lowercase(Locale.ROOT)?.replace('_', '-').orEmpty()
        if (cleaned.isEmpty() || cleaned == "auto" || cleaned == "und") return null
        return when (cleaned) {
            "ja", "jp", "jpn", "japanese", "ja-jp" -> "ja"
            "en", "eng", "english", "en-us", "en-gb", "american english", "british english" -> "en"
            "es", "spa", "spanish", "es-es", "es-mx", "es-419", "es-us" -> "es"
            else -> when (cleaned.substringBefore('-')) {
                "ja", "jp", "jpn" -> "ja"
                "en", "eng" -> "en"
                "es", "spa" -> "es"
                else -> cleaned.substringBefore('-')
            }
        }
    }

    fun isJapanese(language: String): Boolean =
        normalizeExplicit(language) == "ja"
}

/**
 * Resolves the target language for a synthesis request:
 *  1. If [requestedLanguage] is explicitly provided (not blank / not `"auto"`), uses it directly.
 *  2. Otherwise runs [detector] on [text] to classify into `"ja"` / `"en"` / `"es"`.
 */
class LanguageResolver(
    private val detector: TextLanguageDetector,
) {
    suspend fun resolve(requestedLanguage: String?, text: String): LanguageDetectionResult {
        val explicit = LanguageTagNormalizer.normalizeExplicit(requestedLanguage)
        if (explicit != null) {
            return LanguageDetectionResult(
                language = explicit,
                source = "req",
                confidence = 1.0f,
            )
        }
        return detector.detect(text)
    }
}

/**
 * Option A: Pure-Kotlin zero-dependency offline language detector tuned for Japanese, English,
 * and Spanish routing (<1 ms, zero extra APK size, JVM unit-testable).
 *
 * Strategy:
 *  1. Any Hiragana, Katakana, Kanji, or Japanese punctuation -> `"ja"` (keeps Japanese sentences
 *     containing English loanwords/acronyms like `"USB-C で WebSocket"` on the Japanese engine).
 *  2. Spanish-specific characters (`¿`, `¡`, `ñ`, accented vowels) give strong Spanish evidence.
 *  3. Tokenized English vs Spanish function words, common words, and morphological n-grams
 *     disambiguate unaccented ASCII text cleanly.
 */
class PureKotlinLanguageDetector : TextLanguageDetector {

    override suspend fun detect(text: String): LanguageDetectionResult {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) {
            return LanguageDetectionResult(language = "ja", source = "fallback", confidence = 0.5f)
        }

        if (containsJapaneseScript(trimmed)) {
            return LanguageDetectionResult(language = "ja", source = "kotlin", confidence = 0.99f)
        }

        val hasLatinLetters = trimmed.any { ch ->
            (ch in 'A'..'Z') || (ch in 'a'..'z') || (ch in '\u00C0'..'\u024F')
        }
        if (!hasLatinLetters) {
            return LanguageDetectionResult(language = "ja", source = "fallback", confidence = 0.5f)
        }

        var enScore = 0.0
        var esScore = 0.0

        // 1. Direct Spanish punctuation & diacritics
        for (ch in trimmed) {
            when (ch) {
                '¿', '¡', 'ñ', 'Ñ' -> esScore += 6.0
                'á', 'é', 'í', 'ó', 'ú', 'ü', 'Á', 'É', 'Í', 'Ó', 'Ú', 'Ü' -> esScore += 3.5
            }
        }

        // 2. English contractions are strong English cues
        if (ENGLISH_CONTRACTION_REGEX.containsMatchIn(trimmed)) {
            enScore += 4.5
        }

        // 3. Word-level stopword & common vocabulary scoring (accent-folded for ASCII Spanish too)
        val rawTokens = WORD_SPLIT_REGEX.split(trimmed.lowercase(Locale.ROOT)).filter { it.isNotEmpty() }
        for (rawTok in rawTokens) {
            val folded = foldLatinAccents(rawTok)
            if (folded.isEmpty()) continue

            if (folded in STRONG_EN_WORDS) enScore += 3.0
            else if (folded in COMMON_EN_WORDS) enScore += 1.5

            if (folded in STRONG_ES_WORDS) esScore += 3.0
            else if (folded in COMMON_ES_WORDS) esScore += 1.5

            // 4. Morphological suffix / spelling cues for unseen content words
            if (folded.length >= 4) {
                if (folded.endsWith("tion") || folded.endsWith("ing") || folded.endsWith("ight") ||
                    folded.endsWith("ould") || folded.endsWith("ness") || folded.endsWith("ship") ||
                    folded.startsWith("wh") || folded.startsWith("th") || folded.startsWith("sh")
                ) {
                    enScore += 1.2
                }
                if (folded.endsWith("cion") || folded.endsWith("sion") || folded.endsWith("mente") ||
                    folded.endsWith("dad") || folded.endsWith("tad") || folded.endsWith("ando") ||
                    folded.endsWith("iendo") || folded.endsWith("amos") || folded.endsWith("emos") ||
                    folded.endsWith("imos") || folded.endsWith("oso") || folded.endsWith("osa") ||
                    folded.endsWith("ito") || folded.endsWith("ita") || folded.startsWith("qu") ||
                    folded.contains("ll") || folded.contains("rr")
                ) {
                    esScore += 1.2
                }
            }
        }

        val total = enScore + esScore
        if (total <= 0.0) {
            return LanguageDetectionResult(language = "en", source = "kotlin", confidence = 0.55f)
        }
        val lang = if (esScore > enScore) "es" else "en"
        val margin = kotlin.math.abs(esScore - enScore) / total
        val confidence = (0.55f + 0.44f * margin.toFloat()).coerceIn(0.55f, 0.99f)
        return LanguageDetectionResult(language = lang, source = "kotlin", confidence = confidence)
    }

    companion object {
        private val WORD_SPLIT_REGEX = Regex("[^\\p{L}']+")
        private val ENGLISH_CONTRACTION_REGEX = Regex("\\b[a-zA-Z]+'(t|re|ve|ll|d|m|s)\\b")

        fun containsJapaneseScript(text: String): Boolean {
            for (ch in text) {
                val code = ch.code
                val isKana = (code in 0x3040..0x309F) || // Hiragana
                    (code in 0x30A0..0x30FF) || // Katakana
                    (code in 0x31F0..0x31FF) || // Katakana phonetic extensions
                    (code in 0xFF65..0xFF9F) // Halfwidth Katakana
                val isKanji = (code in 0x4E00..0x9FFF) || (code in 0x3400..0x4DBF)
                val isJpPunct = ch == '。' || ch == '、' || ch == '「' || ch == '」' || ch == '『' || ch == '』'
                if (isKana || isKanji || isJpPunct) return true
            }
            return false
        }

        internal fun foldLatinAccents(input: String): String {
            val decomposed = Normalizer.normalize(input, Normalizer.Form.NFD)
            val sb = StringBuilder(decomposed.length)
            for (ch in decomposed) {
                if (Character.getType(ch) != Character.NON_SPACING_MARK.toInt()) {
                    sb.append(ch)
                }
            }
            return sb.toString()
        }

        private val STRONG_EN_WORDS = setOf(
            "the", "and", "is", "are", "was", "were", "have", "has", "had", "you", "your",
            "this", "that", "these", "those", "with", "for", "from", "not", "but", "they",
            "their", "them", "what", "when", "where", "which", "who", "how", "why", "can",
            "will", "would", "should", "could", "hello", "thank", "thanks", "please", "good",
            "morning", "afternoon", "evening", "today", "tomorrow", "yesterday", "about",
            "there", "here", "very", "just", "into", "over", "after", "before", "because",
            "really", "welcome", "weather", "meeting", "check", "confirm", "understand",
            "okay", "yes", "sorry", "excuse", "help", "need", "want", "going", "doing",
            "working", "testing", "speech", "voice", "server", "device", "between", "through",
            "without", "again", "still", "always", "never", "maybe", "already", "nothing",
            "something", "everything", "everyone", "someone", "she", "he", "we", "our", "his", "her",
        )

        private val COMMON_EN_WORDS = setOf(
            "to", "of", "in", "it", "on", "at", "by", "as", "or", "if", "be", "do", "my",
            "so", "up", "out", "all", "one", "two", "now", "new", "day", "time", "way",
            "make", "like", "know", "take", "see", "come", "think", "look", "give", "use",
            "find", "tell", "ask", "work", "seem", "feel", "try", "leave", "call", "keep",
            "let", "begin", "show", "hear", "play", "run", "move", "live", "believe", "bring",
            "happen", "write", "provide", "sit", "stand", "lose", "pay", "meet", "include",
            "continue", "set", "learn", "change", "lead", "watch", "follow", "stop", "create",
            "speak", "read", "allow", "add", "spend", "grow", "open", "walk", "win", "offer",
            "remember", "love", "consider", "appear", "buy", "wait", "serve", "send", "expect",
            "build", "stay", "fall", "cut", "reach", "remain", "suggest", "raise", "pass",
            "sell", "require", "report", "decide", "pull", "right", "next", "great", "little",
            "world", "house", "water", "food", "friend", "friends", "home", "audio", "system",
        )

        private val STRONG_ES_WORDS = setOf(
            "el", "la", "los", "las", "una", "unos", "unas", "del", "que", "por", "para",
            "con", "sin", "sobre", "entre", "pero", "como", "mas", "muy", "este", "esta",
            "estos", "estas", "eso", "esa", "todo", "todos", "toda", "todas", "hola",
            "gracias", "buenos", "buenas", "dias", "tardes", "noches", "favor", "donde",
            "cuando", "quien", "cual", "porque", "tambien", "ahora", "aqui", "siempre",
            "nunca", "mucho", "mucha", "muchos", "muchas", "poco", "bien", "claro",
            "entiendo", "voy", "vamos", "estoy", "estas", "estamos", "estan", "soy", "eres",
            "somos", "son", "tengo", "tienes", "tiene", "tenemos", "tienen", "puedo",
            "puedes", "puede", "podemos", "quiero", "quieres", "quiere", "necesito",
            "ayuda", "hoy", "manana", "ayer", "tiempo", "sistema", "voz", "prueba",
            "dispositivo", "servidor", "confirmar", "revisar", "disculpa", "perdon",
            "adios", "hasta", "luego", "amigo", "amigos", "casa", "trabajo", "agua",
            "comida", "espanol", "hablar", "escuchar", "leer", "escribir", "hacer",
            "decir", "ver", "saber", "poder", "querer", "llegar", "pasar", "deber",
            "poner", "parecer", "quedar", "creer", "llevar", "dejar", "seguir", "encontrar",
            "llamar", "venir", "pensar", "salir", "volver", "tomar", "conocer", "vivir",
            "sentir", "tratar", "mirar", "contar", "empezar", "esperar", "buscar", "existir",
            "entrar", "trabajar", "recordar", "terminar", "permitir", "aparecer", "conseguir",
            "comenzar", "servir", "sacar", "necesitar", "mantener", "resultar", "caer",
            "cambiar", "presentar", "crear", "abrir", "considerar", "oir", "acabar",
            "nuestro", "nuestra", "nuestros", "nuestras", "nosotros", "vosotros", "ellos", "ellas",
            "usted", "ustedes", "contigo", "conmigo", "algun", "alguna", "ningun", "ninguna",
        )

        private val COMMON_ES_WORDS = setOf(
            "de", "en", "un", "al", "es", "si", "su", "sus", "mi", "mis", "tu", "tus",
            "yo", "te", "se", "le", "lo", "les", "nos", "ya", "ni", "ha", "han", "he",
            "hay", "ser", "ir", "va", "van", "vez", "dia", "ano", "anos", "vida", "mundo",
            "parte", "lugar", "caso", "forma", "mujer", "hombre", "noche", "punto", "mano",
            "pais", "ciudad", "nombre", "agua", "camino", "puerta", "hora", "horas",
            "nuevo", "nueva", "gran", "grande", "bueno", "buena", "mejor", "peor", "mayor",
            "menor", "mismo", "misma", "otro", "otra", "otros", "otras", "cada", "solo",
            "despues", "antes", "durante", "hacia", "desde", "contra", "bajo", "segun",
            "mientras", "aunque", "entonces", "asi", "casi", "todavia", "aun", "ademas",
            "sintesis", "texto", "audio", "idioma", "mensaje", "pregunta", "respuesta",
        )
    }
}

/**
 * Option B: On-device Google ML Kit Language Identification (`com.google.mlkit:language-id`)
 * with Japanese-script fast path (so JA+EN mixed sentences stay on the Japanese engine) and
 * automatic fallback to [PureKotlinLanguageDetector] whenever ML Kit returns `"und"` or is
 * unavailable (e.g. JVM unit tests).
 */
class MlKitLanguageDetector(
    private val fallback: PureKotlinLanguageDetector = PureKotlinLanguageDetector(),
    private val confidenceThreshold: Float = 0.35f,
) : TextLanguageDetector {

    @Volatile
    private var identifier: LanguageIdentifier? = null

    private fun getOrCreateIdentifier(): LanguageIdentifier? {
        val existing = identifier
        if (existing != null) return existing
        return synchronized(this) {
            identifier ?: runCatching {
                val options = LanguageIdentificationOptions.Builder()
                    .setConfidenceThreshold(confidenceThreshold)
                    .build()
                LanguageIdentification.getClient(options)
            }.getOrNull()?.also { identifier = it }
        }
    }

    override suspend fun detect(text: String): LanguageDetectionResult {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) {
            return LanguageDetectionResult(language = "ja", source = "fallback", confidence = 0.5f)
        }
        // Keep Japanese sentences with embedded English words (e.g. "Galaxy S26 Ultra の USB-C")
        // strictly on the Japanese TTS engine.
        if (PureKotlinLanguageDetector.containsJapaneseScript(trimmed)) {
            return LanguageDetectionResult(language = "ja", source = "mlkit-ja", confidence = 0.99f)
        }
        val hasLatinLetters = trimmed.any { ch ->
            (ch in 'A'..'Z') || (ch in 'a'..'z') || (ch in '\u00C0'..'\u024F')
        }
        if (!hasLatinLetters) {
            return LanguageDetectionResult(language = "ja", source = "fallback", confidence = 0.5f)
        }

        val client = getOrCreateIdentifier()
        if (client != null) {
            val identified = runCatching {
                client.identifyPossibleLanguages(trimmed).awaitTask()
            }.getOrNull()
            if (!identified.isNullOrEmpty()) {
                val best = identified
                    .mapNotNull { candidate ->
                        val norm = LanguageTagNormalizer.normalizeExplicit(candidate.languageTag)
                        if (norm == "ja" || norm == "en" || norm == "es") {
                            norm to candidate.confidence
                        } else {
                            null
                        }
                    }
                    .maxByOrNull { it.second }
                if (best != null && best.second >= confidenceThreshold) {
                    return LanguageDetectionResult(
                        language = best.first,
                        source = "mlkit",
                        confidence = best.second,
                    )
                }
            }
        }
        val fb = fallback.detect(trimmed)
        return fb.copy(source = "mlkit->${fb.source}")
    }

    override fun close() {
        val current = synchronized(this) {
            identifier.also { identifier = null }
        }
        runCatching { current?.close() }
    }

    companion object {
        private suspend fun <T> Task<T>.awaitTask(): T = suspendCancellableCoroutine { cont ->
            addOnSuccessListener { result ->
                if (cont.isActive) cont.resume(result)
            }
            addOnFailureListener { exc ->
                if (cont.isActive) cont.resumeWithException(exc)
            }
            addOnCanceledListener {
                cont.cancel()
            }
        }
    }
}
