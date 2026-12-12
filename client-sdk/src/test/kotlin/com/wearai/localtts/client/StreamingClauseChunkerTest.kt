package com.wearai.localtts.client

import com.wearai.localtts.client.chunking.SpeechTextSanitizer
import com.wearai.localtts.client.chunking.StreamingClauseChunker
import com.wearai.localtts.client.chunking.chunkForTts
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamingClauseChunkerTest {

    @Test
    fun splitsJapaneseSentencesAndEarlyFirstClause() = runTest {
        val tokens = flowOf(
            "あ、わかりました。",
            "すぐ右手のポスターに、",
            "Gemma 4 の構成図がありますよ。",
        )
        val segments = tokens.chunkForTts().toList()
        assertEquals(2, segments.size)
        assertEquals("あ、わかりました。", segments[0])
        assertEquals("すぐ右手のポスターに、Gemma 4 の構成図がありますよ。", segments[1])
    }

    @Test
    fun firstClauseFlushesEarlyAtCommaForLowTtfa() {
        val chunker = StreamingClauseChunker()
        val out = chunker.push("今の構成だと、カメラとマイクの処理を端末エーに任せて、音声合成だけを逃がします。")
        assertTrue("Expected early first clause split at Japanese comma", out.size >= 2)
        assertEquals("今の構成だと、カメラとマイクの処理を端末エーに任せて、", out[0])
    }

    @Test
    fun doesNotSplitDecimalNumbersInEnglish() = runTest {
        val tokens = flowOf("The model uses 1.7 billion parameters. It runs smoothly!")
        val segments = tokens.chunkForTts().toList()
        assertEquals(2, segments.size)
        assertEquals("The model uses 1.7 billion parameters.", segments[0])
        assertEquals("It runs smoothly!", segments[1])
    }

    @Test
    fun sanitizerStripsMarkdownBulletsAndUrls() {
        val raw = "## 概要\n- **重要**: 詳細は https://example.com/docs を参照してください。"
        val cleaned = SpeechTextSanitizer.sanitize(raw)
        assertTrue(!cleaned.contains("**"))
        assertTrue(!cleaned.contains("##"))
        assertTrue(!cleaned.contains("https://"))
        assertTrue(cleaned.contains("重要"))
    }
}
