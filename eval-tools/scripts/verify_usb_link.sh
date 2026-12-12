#!/usr/bin/env bash
# Phase 1A Hardware Gate: Verify USB-C direct tethering (RNDIS/NCM) between
# Galaxy S26 Ultra A (WearableAgent) and Galaxy S26 Ultra B (LocalTtsServer).
#
# Usage:
#   ./eval-tools/scripts/verify_usb_link.sh <SERIAL_A> <SERIAL_B> [SERVER_PORT]
#
# Notes:
#   - Both phones may be inspected over wireless ADB (`adb pair` / `adb connect`)
#     while their USB-C ports are directly connected to each other.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <SERIAL_A> <SERIAL_B> [SERVER_PORT]" >&2
  exit 1
fi

SERIAL_A="$1"
SERIAL_B="$2"
PORT="${3:-8765}"

echo "=== [1/5] Device Info ==="
echo "Device A (${SERIAL_A}): $(adb -s "${SERIAL_A}" shell getprop ro.product.model | tr -d '\r') / Android $(adb -s "${SERIAL_A}" shell getprop ro.build.version.release | tr -d '\r')"
echo "Device B (${SERIAL_B}): $(adb -s "${SERIAL_B}" shell getprop ro.product.model | tr -d '\r') / Android $(adb -s "${SERIAL_B}" shell getprop ro.build.version.release | tr -d '\r')"

echo ""
echo "=== [2/5] USB Tethering Interface Discovery ==="
echo "--- Device B (Server / Tether Host) interfaces ---"
adb -s "${SERIAL_B}" shell "ip -4 addr show | grep -E 'inet |usb|rndis|ncm|eth'" || true

echo "--- Device A (Client) USB/Ethernet interfaces & routes ---"
adb -s "${SERIAL_A}" shell "ip -4 addr show | grep -E 'inet |usb|rndis|ncm|eth'" || true
adb -s "${SERIAL_A}" shell "ip route show table all | grep -E 'usb|rndis|ncm|eth'" || true

USB_GW="$(adb -s "${SERIAL_A}" shell "ip route show table all | awk '/(usb|rndis|ncm|eth)[0-9].*via/{print \$3; exit}'" | tr -d '\r')"
if [[ -z "${USB_GW}" ]]; then
  USB_GW="$(adb -s "${SERIAL_B}" shell "ip -4 -o addr show | awk '/(rndis|usb|ncm)[0-9]/{split(\$4,a,\"/\"); print a[1]; exit}'" | tr -d '\r')"
fi

if [[ -z "${USB_GW}" ]]; then
  echo "[FAIL] Could not detect USB tethering gateway IP. Ensure USB tethering is ON on Device B." >&2
  exit 2
fi
echo "[OK] Detected Device B USB IP: ${USB_GW}"

echo ""
echo "=== [3/5] USB RTT & Jitter Measurement (20 pings) ==="
adb -s "${SERIAL_A}" shell "ping -c 20 -i 0.1 ${USB_GW}"

echo ""
echo "=== [4/5] Dual-Homed Check (Device A Internet via Wi-Fi/5G while USB is linked) ==="
if adb -s "${SERIAL_A}" shell "ping -c 3 -W 2 8.8.8.8 >/dev/null 2>&1"; then
  echo "[OK] Device A retains external connectivity alongside USB link."
else
  echo "[WARN] Device A cannot reach 8.8.8.8 (expected in full Airplane Mode; if Wi-Fi/5G is ON, ensure UsbNetworkBinder binds only TTS sockets)."
fi

echo ""
echo "=== [5/5] LocalTtsServer /health Probe (if server-app is running on Device B) ==="
if adb -s "${SERIAL_A}" shell "curl -fsS --max-time 3 http://${USB_GW}:${PORT}/health" 2>/dev/null; then
  echo ""
  echo "[OK] LocalTtsServer is reachable over USB at http://${USB_GW}:${PORT}"
else
  echo "[INFO] LocalTtsServer not responding on port ${PORT} yet (normal before Phase 2 APK install)."
fi
