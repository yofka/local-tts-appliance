package com.wearai.localtts.client.net

import android.content.Context
import android.net.ConnectivityManager
import android.net.LinkProperties
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import com.wearai.localtts.protocol.TtsProtocolConstants
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import okhttp3.OkHttpClient
import java.net.Inet4Address
import java.util.concurrent.TimeUnit
import javax.net.SocketFactory

enum class TransportKind {
    USB_ETHERNET,
    WIFI_FALLBACK,
    DISCONNECTED,
}

data class ResolvedEndpoint(
    val transport: TransportKind,
    val host: String,
    val port: Int,
    val socketFactory: SocketFactory?,
) {
    val wsUrl: String get() = "ws://$host:$port${TtsProtocolConstants.WS_STREAM_PATH}"
    val healthUrl: String get() = "http://$host:$port${TtsProtocolConstants.HEALTH_PATH}"
}

/**
 * Discovers the direct USB-C tethering link (Android `TRANSPORT_ETHERNET` via RNDIS/NCM)
 * to Galaxy S26 Ultra (Terminal B) and provides a dedicated `SocketFactory` bound solely
 * to that USB network.
 *
 * Crucially, this does NOT call `ConnectivityManager.bindProcessToNetwork()`, allowing
 * Terminal A (`WearableAgent`) to keep internet access over Wi-Fi/5G for cloud APIs
 * while routing all TTS WebSocket traffic exclusively over USB-C.
 */
class UsbNetworkBinder(
    context: Context,
    private val serverPort: Int = TtsProtocolConstants.DEFAULT_PORT,
    private val wifiFallbackHost: String? = null,
) {
    private val connectivityManager =
        context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager

    private val _endpoint = MutableStateFlow(initialFallbackEndpoint())
    val endpoint: StateFlow<ResolvedEndpoint> = _endpoint.asStateFlow()

    @Volatile
    private var usbNetwork: Network? = null

    private var registered = false

    private val usbCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) {
            usbNetwork = network
            updateFromLinkProperties(network, connectivityManager.getLinkProperties(network))
        }

        override fun onLinkPropertiesChanged(network: Network, linkProperties: LinkProperties) {
            if (network == usbNetwork || usbNetwork == null) {
                usbNetwork = network
                updateFromLinkProperties(network, linkProperties)
            }
        }

        override fun onLost(network: Network) {
            if (network == usbNetwork) {
                usbNetwork = null
                _endpoint.value = initialFallbackEndpoint()
            }
        }
    }

    fun startMonitoring() {
        if (registered) return
        val request = NetworkRequest.Builder()
            .addTransportType(NetworkCapabilities.TRANSPORT_ETHERNET)
            // Do NOT require NET_CAPABILITY_INTERNET so fully offline / airplane-mode USB links match!
            .removeCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
            .build()
        connectivityManager.registerNetworkCallback(request, usbCallback)
        registered = true
    }

    fun stopMonitoring() {
        if (!registered) return
        runCatching { connectivityManager.unregisterNetworkCallback(usbCallback) }
        registered = false
        usbNetwork = null
        _endpoint.value = initialFallbackEndpoint()
    }

    /**
     * Builds an OkHttpClient whose sockets are explicitly pinned to the USB network
     * when USB tethering is active, or default routing for Wi-Fi fallback.
     */
    fun buildOkHttpClient(resolved: ResolvedEndpoint = _endpoint.value): OkHttpClient {
        val builder = OkHttpClient.Builder()
            .connectTimeout(3, TimeUnit.SECONDS)
            .readTimeout(0, TimeUnit.MILLISECONDS) // Required for long-lived WebSocket streams
            .pingInterval(15, TimeUnit.SECONDS)

        resolved.socketFactory?.let { sf ->
            builder.socketFactory(sf)
        }
        return builder.build()
    }

    private fun updateFromLinkProperties(network: Network, linkProperties: LinkProperties?) {
        val gatewayIp = extractGatewayIpv4(linkProperties) ?: return
        _endpoint.value = ResolvedEndpoint(
            transport = TransportKind.USB_ETHERNET,
            host = gatewayIp,
            port = serverPort,
            socketFactory = network.socketFactory,
        )
    }

    private fun initialFallbackEndpoint(): ResolvedEndpoint {
        val fallback = wifiFallbackHost?.takeIf { it.isNotBlank() }
        return if (fallback != null) {
            ResolvedEndpoint(
                transport = TransportKind.WIFI_FALLBACK,
                host = fallback,
                port = serverPort,
                socketFactory = null,
            )
        } else {
            ResolvedEndpoint(
                transport = TransportKind.DISCONNECTED,
                host = "",
                port = serverPort,
                socketFactory = null,
            )
        }
    }

    companion object {
        /**
         * Extracts the USB tethering host (Terminal B) IPv4 gateway address from LinkProperties.
         */
        fun extractGatewayIpv4(linkProperties: LinkProperties?): String? {
            if (linkProperties == null) return null
            // 1. Prefer explicit default route gateway IPv4
            for (route in linkProperties.routes) {
                val gw = route.gateway
                if (gw is Inet4Address && !gw.isAnyLocalAddress && !gw.isLoopbackAddress) {
                    return gw.hostAddress
                }
            }
            // 2. Fallback: DHCP server address on newer Android builds
            val dhcp = linkProperties.dhcpServerAddress
            if (dhcp is Inet4Address && !dhcp.isLoopbackAddress) {
                return dhcp.hostAddress
            }
            return null
        }
    }
}
