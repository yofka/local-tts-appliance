package com.wearai.localtts.server.service

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Debug
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import com.wearai.localtts.server.net.DeviceTelemetrySnapshot
import java.io.File
import java.net.Inet4Address
import java.net.NetworkInterface
import kotlin.math.abs

/**
 * Sampling abstraction so [ResourceMonitor] can be unit-tested on JVM without Android framework classes.
 */
interface ResourceSampler {
    fun sample(isSynthesizing: Boolean): ResourceSample
    fun snapshot(): DeviceTelemetrySnapshot
}

/**
 * Monitors Galaxy S26 Ultra (Terminal B) thermal status, thermal headroom, process CPU usage,
 * thread count, detailed PSS / Heap / device RAM, battery temperature / power draw,
 * and active local IPv4 addresses (prioritizing USB RNDIS/NCM interfaces before Wi-Fi).
 */
class ThermalMemoryWatchdog(
    private val context: Context,
) : ResourceSampler {

    private val powerManager: PowerManager =
        context.getSystemService(Context.POWER_SERVICE) as PowerManager
    private val activityManager: ActivityManager? =
        context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
    private val batteryManager: BatteryManager? =
        context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager

    private val sampleLock = Any()
    private var prevCpuMs: Long = -1L
    private var prevWallMs: Long = -1L
    private var cachedHeadroom: Float? = null
    private var lastHeadroomQueryMs: Long = 0L
    private var cachedAddresses: List<String> = emptyList()
    private var lastAddressQueryMs: Long = 0L
    private var lastSample: ResourceSample? = null
    private var lastSampleWallMs: Long = 0L

    override fun sample(isSynthesizing: Boolean): ResourceSample = synchronized(sampleLock) {
        val nowWall = SystemClock.elapsedRealtime()
        val nowEpoch = System.currentTimeMillis()
        val cached = lastSample
        if (cached != null && (nowWall - lastSampleWallMs) < MIN_SAMPLE_DEDUP_MS) {
            return cached.copy(
                timestampMs = nowEpoch,
                isSynthesizing = isSynthesizing,
            )
        }

        val cpuCores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val curCpuMs = Process.getElapsedCpuTime()
        val (cpuPct, activeCores) = computeProcessCpuUsage(
            prevCpuMs = prevCpuMs,
            curCpuMs = curCpuMs,
            prevWallMs = prevWallMs,
            curWallMs = nowWall,
            cpuCores = cpuCores,
        )
        prevCpuMs = curCpuMs
        prevWallMs = nowWall

        val memInfo = Debug.MemoryInfo()
        runCatching { Debug.getMemoryInfo(memInfo) }
        val totalPssKb = memInfo.totalPss.takeIf { it > 0 }?.toLong() ?: Debug.getPss()
        val memoryPssMb = (totalPssKb / 1024L).toInt().coerceAtLeast(0)
        val nativePssMb = (memInfo.nativePss / 1024).coerceAtLeast(0)
        val dalvikPssMb = (memInfo.dalvikPss / 1024).coerceAtLeast(0)
        val otherPssMb = (memInfo.otherPss / 1024).coerceAtLeast(0)

        val nativeHeapMb = (Debug.getNativeHeapAllocatedSize() / BYTES_PER_MB).toInt().coerceAtLeast(0)
        val rt = Runtime.getRuntime()
        val jvmHeapUsedMb = ((rt.totalMemory() - rt.freeMemory()) / BYTES_PER_MB).toInt().coerceAtLeast(0)
        val jvmHeapMaxMb = (rt.maxMemory() / BYTES_PER_MB).toInt().coerceAtLeast(0)

        var deviceAvailRamMb = 0
        var deviceTotalRamMb = 0
        val am = activityManager
        if (am != null) {
            runCatching {
                val sysMem = ActivityManager.MemoryInfo()
                am.getMemoryInfo(sysMem)
                deviceAvailRamMb = (sysMem.availMem / BYTES_PER_MB).toInt().coerceAtLeast(0)
                deviceTotalRamMb = (sysMem.totalMem / BYTES_PER_MB).toInt().coerceAtLeast(0)
            }
        }

        val threadCount = readProcessThreadCount()
        val thermalLabel = mapThermalStatus(powerManager.currentThermalStatus)
        val headroom = queryThermalHeadroomCached(nowWall)

        val batteryIntent = runCatching {
            context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        }.getOrNull()
        val tempTenths = batteryIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
        val batteryTempC = tempTenths?.takeIf { it != Int.MIN_VALUE && it > -500 && it < 1500 }?.let { it / 10f }
        val level = batteryIntent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = batteryIntent?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
        val batteryLevelPct = if (level >= 0 && scale > 0) ((level * 100) / scale).coerceIn(0, 100) else null
        val batteryStatus = batteryIntent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val isCharging = batteryStatus == BatteryManager.BATTERY_STATUS_CHARGING ||
            batteryStatus == BatteryManager.BATTERY_STATUS_FULL
        val voltageMv = batteryIntent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1)?.takeIf { it > 0 }
        val rawCurrent = runCatching {
            batteryManager?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
        }.getOrNull()
        val batteryCurrentMa = rawCurrent?.let { normalizeBatteryCurrentMa(it) }
        val powerWatts = computePowerWatts(batteryCurrentMa, voltageMv)

        val result = ResourceSample(
            timestampMs = nowEpoch,
            isSynthesizing = isSynthesizing,
            appCpuPercent = cpuPct,
            activeCores = activeCores,
            cpuCoreCount = cpuCores,
            threadCount = threadCount,
            memoryPssMb = memoryPssMb,
            nativePssMb = nativePssMb,
            dalvikPssMb = dalvikPssMb,
            otherPssMb = otherPssMb,
            nativeHeapMb = nativeHeapMb,
            jvmHeapUsedMb = jvmHeapUsedMb,
            jvmHeapMaxMb = jvmHeapMaxMb,
            deviceAvailRamMb = deviceAvailRamMb,
            deviceTotalRamMb = deviceTotalRamMb,
            thermalState = thermalLabel,
            thermalHeadroom = headroom,
            batteryTempC = batteryTempC,
            batteryLevelPct = batteryLevelPct,
            isCharging = isCharging,
            batteryCurrentMa = batteryCurrentMa,
            powerWatts = powerWatts,
        )
        lastSample = result
        lastSampleWallMs = nowWall
        result
    }

    override fun snapshot(): DeviceTelemetrySnapshot {
        val res = sample(isSynthesizing = false)
        val addresses = queryLocalAddressesCached()
        return DeviceTelemetrySnapshot(
            thermalState = res.thermalState,
            memoryPssMb = res.memoryPssMb,
            localAddresses = addresses,
            resourceSample = res,
        )
    }

    fun isIgnoringBatteryOptimizations(): Boolean {
        return powerManager.isIgnoringBatteryOptimizations(context.packageName)
    }

    private fun queryThermalHeadroomCached(nowWall: Long): Float? {
        if ((nowWall - lastHeadroomQueryMs) >= HEADROOM_CACHE_MS || lastHeadroomQueryMs == 0L) {
            lastHeadroomQueryMs = nowWall
            val reading = runCatching { powerManager.getThermalHeadroom(10) }.getOrNull()
            if (reading != null && !reading.isNaN() && reading.isFinite() && reading >= 0f) {
                cachedHeadroom = reading
            }
        }
        return cachedHeadroom
    }

    private fun queryLocalAddressesCached(): List<String> = synchronized(sampleLock) {
        val nowWall = SystemClock.elapsedRealtime()
        if ((nowWall - lastAddressQueryMs) >= ADDRESS_CACHE_MS || lastAddressQueryMs == 0L) {
            lastAddressQueryMs = nowWall
            cachedAddresses = discoverLocalIpv4Addresses()
        }
        cachedAddresses
    }

    companion object {
        private const val BYTES_PER_MB = 1024L * 1024L
        private const val MIN_SAMPLE_DEDUP_MS = 120L
        private const val HEADROOM_CACHE_MS = 2_000L
        private const val ADDRESS_CACHE_MS = 2_000L

        internal fun computeProcessCpuUsage(
            prevCpuMs: Long,
            curCpuMs: Long,
            prevWallMs: Long,
            curWallMs: Long,
            cpuCores: Int,
        ): Pair<Float, Float> {
            if (prevCpuMs < 0L || prevWallMs < 0L) return 0f to 0f
            val deltaWall = curWallMs - prevWallMs
            if (deltaWall <= 0L) return 0f to 0f
            val deltaCpu = (curCpuMs - prevCpuMs).coerceAtLeast(0L)
            val safeCores = cpuCores.coerceAtLeast(1)
            val activeCores = (deltaCpu.toDouble() / deltaWall.toDouble())
                .coerceIn(0.0, safeCores.toDouble())
                .toFloat()
            val normalizedPct = ((activeCores / safeCores.toFloat()) * 100f).coerceIn(0f, 100f)
            return normalizedPct to activeCores
        }

        internal fun normalizeBatteryCurrentMa(rawValue: Int): Float? {
            if (rawValue == Int.MIN_VALUE || rawValue == 0) return null
            val absRaw = abs(rawValue.toLong())
            // Standard Android reports microamperes (uA); some vendor HALs report milliamperes (mA).
            return if (absRaw >= 20_000L) {
                rawValue / 1000f
            } else {
                rawValue.toFloat()
            }
        }

        internal fun computePowerWatts(currentMa: Float?, voltageMv: Int?): Float? {
            if (currentMa == null || voltageMv == null || voltageMv <= 0) return null
            val watts = (abs(currentMa) * (voltageMv / 1000f)) / 1000f
            return if (watts.isFinite() && watts >= 0f && watts < 100f) watts else null
        }

        internal fun parseThreadCountFromProcStatus(statusText: String): Int? {
            statusText.lineSequence().forEach { line ->
                if (line.startsWith("Threads:")) {
                    return line.substringAfter("Threads:").trim().toIntOrNull()
                }
            }
            return null
        }

        private fun readProcessThreadCount(): Int {
            val fromProc = runCatching {
                val file = File("/proc/self/status")
                if (file.canRead()) {
                    parseThreadCountFromProcStatus(file.readText())
                } else {
                    null
                }
            }.getOrNull()
            return fromProc ?: Thread.activeCount()
        }

        fun mapThermalStatus(status: Int): String = when (status) {
            PowerManager.THERMAL_STATUS_NONE -> "NONE"
            PowerManager.THERMAL_STATUS_LIGHT -> "LIGHT"
            PowerManager.THERMAL_STATUS_MODERATE -> "MODERATE"
            PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE"
            PowerManager.THERMAL_STATUS_CRITICAL -> "CRITICAL"
            PowerManager.THERMAL_STATUS_EMERGENCY -> "EMERGENCY"
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "SHUTDOWN"
            else -> "UNKNOWN($status)"
        }

        fun discoverLocalIpv4Addresses(): List<String> {
            val usbAddrs = mutableListOf<String>()
            val wifiAddrs = mutableListOf<String>()
            val otherAddrs = mutableListOf<String>()

            runCatching {
                val interfaces = NetworkInterface.getNetworkInterfaces() ?: return emptyList()
                for (iface in interfaces.toList()) {
                    if (!iface.isUp || iface.isLoopback) continue
                    val name = iface.name.lowercase()
                    for (addr in iface.inetAddresses.toList()) {
                        if (addr !is Inet4Address || addr.isLoopbackAddress) continue
                        val ip = addr.hostAddress ?: continue
                        val label = "$name:$ip"
                        when {
                            name.startsWith("rndis") || name.startsWith("usb") ||
                                name.startsWith("ncm") || name.startsWith("eth") -> usbAddrs.add(label)
                            name.startsWith("wlan") || name.startsWith("ap") ||
                                name.startsWith("swlan") -> wifiAddrs.add(label)
                            else -> otherAddrs.add(label)
                        }
                    }
                }
            }
            return usbAddrs + wifiAddrs + otherAddrs
        }
    }
}
