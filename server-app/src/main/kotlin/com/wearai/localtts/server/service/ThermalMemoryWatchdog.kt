package com.wearai.localtts.server.service

import android.content.Context
import android.os.Debug
import android.os.PowerManager
import com.wearai.localtts.server.net.DeviceTelemetrySnapshot
import java.net.Inet4Address
import java.net.NetworkInterface

/**
 * Monitors Galaxy S26 Ultra (Terminal B) thermal status, process PSS memory,
 * and active local IPv4 addresses (prioritizing USB RNDIS/NCM interfaces before Wi-Fi).
 */
class ThermalMemoryWatchdog(
    private val context: Context,
) {
    private val powerManager: PowerManager =
        context.getSystemService(Context.POWER_SERVICE) as PowerManager

    fun snapshot(): DeviceTelemetrySnapshot {
        val thermalLabel = mapThermalStatus(powerManager.currentThermalStatus)
        val pssMb = (Debug.getPss() / 1024L).toInt()
        val addresses = discoverLocalIpv4Addresses()
        return DeviceTelemetrySnapshot(
            thermalState = thermalLabel,
            memoryPssMb = pssMb,
            localAddresses = addresses,
        )
    }

    fun isIgnoringBatteryOptimizations(): Boolean {
        return powerManager.isIgnoringBatteryOptimizations(context.packageName)
    }

    companion object {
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
