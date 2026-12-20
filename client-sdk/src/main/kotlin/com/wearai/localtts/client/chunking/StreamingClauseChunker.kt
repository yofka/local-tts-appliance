package com.wearai.localtts.client.chunking

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

data class ChunkerConfig(
    /** Minimum chars before flushing the very first clause at a comma for minimal TTFA. */
    val firstClauseMinChars: Int = 12,
    /** Hard cap on the first clause if no punctuation arrives early. */
    val firstClauseMaxChars: Int = 32,
    /** After the first clause, split long sentences at commas/spaces once exceeding this length. */
    val subsequentSoftLimitChars: Int = 48,
    /** Absolute safety cap per segment to bound neural TTS memory/latency. */
    val hardLimitChars: Int = 120,
    /** Minimum chars before splitting on sentence terminators (`。`, `.`, etc.) so very short replies stay grouped. */
    val minTerminatorChars: Int = 0,
)

/**
 * Strips Markdown syntax, bullets, and raw URLs from LLM tokens so TTS receives
 * clean spoken prose rather than symbols.
 */
object SpeechTextSanitizer {
    private val markdownFenceRegex = Regex("```[\\s\\S]*?```")
    private val urlRegex = Regex("https?://\\S+")
    private val bulletPrefixRegex = Regex("(?m)^\\s*[-*•]+\\s+")
    private val headingPrefixRegex = Regex("(?m)^\\s*#{1,6}\\s+")
    private val inlineMarkdownRegex = Regex("[*_`~]")
    private val multiSpaceRegex = Regex("[ \\t]{2,}")

    fun sanitize(raw: String): String {
        return raw
            .replace(markdownFenceRegex, " ")
            .replace(urlRegex, " ")
            .replace(bulletPrefixRegex, "")
            .replace(headingPrefixRegex, "")
            .replace(inlineMarkdownRegex, "")
            .replace(multiSpaceRegex, " ")
            .trim()
    }
}

/**
 * Splits streaming LLM output (e.g. Gemma 4 E2B tokens on Terminal A) into natural
 * Japanese/English/mixed speech clauses:
 *  - Segment 0 optimizes TTFA by flushing early on sentence boundaries or commas >= 12 chars.
 *  - Subsequent segments favor whole sentences to preserve Fenrir-like natural prosody and pacing.
 */
class StreamingClauseChunker(
    private val config: ChunkerConfig = ChunkerConfig(),
) {
    private val buffer = StringBuilder()
    private var emittedCount = 0

    fun push(token: String): List<String> {
        if (token.isEmpty()) return emptyList()
        buffer.append(token)
        val emitted = mutableListOf<String>()

        while (true) {
            val splitIndex = findSplitIndex(buffer, isFirstSegment = (emittedCount == 0))
            if (splitIndex < 0) break

            val rawSegment = buffer.substring(0, splitIndex + 1)
            buffer.delete(0, splitIndex + 1)

            val cleaned = SpeechTextSanitizer.sanitize(rawSegment)
            if (cleaned.isNotEmpty()) {
                emitted.add(cleaned)
                emittedCount++
            }
        }
        return emitted
    }

    fun flush(): String? {
        if (buffer.isEmpty()) return null
        val cleaned = SpeechTextSanitizer.sanitize(buffer.toString())
        buffer.setLength(0)
        return cleaned.takeIf { it.isNotEmpty() }?.also { emittedCount++ }
    }

    fun reset() {
        buffer.setLength(0)
        emittedCount = 0
    }

    private fun findSplitIndex(sb: CharSequence, isFirstSegment: Boolean): Int {
        val len = sb.length
        if (len == 0) return -1

        // 1. Find earliest sentence-ending punctuation at or after minTerminatorChars
        var firstTerminator = -1
        for (i in 0 until len) {
            if (isSentenceTerminator(sb, i, sb[i]) && (i + 1) >= config.minTerminatorChars) {
                firstTerminator = i
                break
            }
        }

        // 2. For the first clause (TTFA priority), split at an earlier comma/pause once >= firstClauseMinChars
        if (isFirstSegment) {
            val commaSearchLimit = if (firstTerminator >= 0) firstTerminator else len
            if (commaSearchLimit >= config.firstClauseMinChars) {
                for (i in config.firstClauseMinChars - 1 until commaSearchLimit) {
                    if (isClausePause(sb, i)) return i
                }
            }
            if (firstTerminator in 0 until config.subsequentSoftLimitChars) {
                return firstTerminator
            }
            if (len >= config.firstClauseMaxChars) {
                return findFallbackCut(sb, config.firstClauseMaxChars)
            }
            return firstTerminator
        }

        // 3. For subsequent clauses, split on sentence terminator first
        if (firstTerminator >= 0) {
            return firstTerminator
        }

        // 4. Split long sentences without terminators at commas/spaces once exceeding soft limit
        if (len >= config.subsequentSoftLimitChars) {
            for (i in config.subsequentSoftLimitChars - 1 downTo (config.subsequentSoftLimitChars / 2)) {
                if (isClausePause(sb, i)) return i
            }
        }
        if (len >= config.hardLimitChars) {
            return findFallbackCut(sb, config.hardLimitChars)
        }
        return -1
    }

    private fun isSentenceTerminator(sb: CharSequence, index: Int, c: Char): Boolean {
        if (c == '。' || c == '！' || c == '？' || c == '\n') return true
        if (c == '!' || c == '?') return true
        if (c == '.') {
            // Avoid splitting decimal numbers like "3.5" or abbreviations mid-token
            val prevIsDigit = index > 0 && sb[index - 1].isDigit()
            val next = if (index + 1 < sb.length) sb[index + 1] else null
            if (prevIsDigit && next != null && next.isDigit()) return false
            if (next == null || next.isWhitespace() || next == '"' || next == '\'' || next == ')') {
                return index >= 2
            }
        }
        return false
    }

    private fun isClausePause(sb: CharSequence, index: Int): Boolean {
        val c = sb[index]
        if (c == '、' || c == '；' || c == '…' || c == '—') return true
        if (c == ',' || c == ';') {
            val next = if (index + 1 < sb.length) sb[index + 1] else null
            return next == null || next.isWhitespace()
        }
        return false
    }

    private fun findFallbackCut(sb: CharSequence, limit: Int): Int {
        val maxIdx = minOf(limit - 1, sb.length - 1)
        // Prefer cutting at whitespace for English/mixed text
        for (i in maxIdx downTo maxOf(0, maxIdx - 12)) {
            if (sb[i].isWhitespace()) return i
        }
        return maxIdx
    }
}

fun Flow<String>.chunkForTts(config: ChunkerConfig = ChunkerConfig()): Flow<String> = flow {
    val chunker = StreamingClauseChunker(config)
    collect { token ->
        for (segment in chunker.push(token)) {
            emit(segment)
        }
    }
    chunker.flush()?.let { emit(it) }
}
