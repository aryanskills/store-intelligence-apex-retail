#!/usr/bin/env bash
# run.sh — Process all CCTV clips and feed events into the API
#
# Usage:
#   ./pipeline/run.sh [VIDEO_DIR] [API_URL] [STORE_ID]
#
# Defaults:
#   VIDEO_DIR = ./sample_data
#   API_URL   = http://localhost:8000
#   STORE_ID  = STORE_BLR_002
#
# The script processes cameras in this order:
#   1. Entry camera (CAM_3) — establishes entry/exit events
#   2. Zone cameras (CAM_1, CAM_2) — establishes zone events
#   3. Billing camera (CAM_5) — establishes billing/queue events
#
# Cross-camera deduplication is handled by the shared ReIDModule state
# within a single Python process (all cameras processed sequentially).

set -euo pipefail

VIDEO_DIR="${1:-./sample_data}"
API_URL="${2:-http://localhost:8000}"
STORE_ID="${3:-STORE_BLR_002}"
OUTPUT_DIR="./output_events"
LAYOUT_FILE="${VIDEO_DIR}/store_layout.json"
DEVICE="${DEVICE:-cpu}"
SKIP_FRAMES="${SKIP_FRAMES:-2}"

mkdir -p "${OUTPUT_DIR}"

echo "============================================="
echo " Store Intelligence Detection Pipeline"
echo " Store:     ${STORE_ID}"
echo " Video dir: ${VIDEO_DIR}"
echo " API:       ${API_URL}"
echo " Output:    ${OUTPUT_DIR}"
echo " Device:    ${DEVICE}"
echo "============================================="

# Wait for API to be ready
echo "Waiting for API..."
for i in $(seq 1 30); do
  if curl -sf "${API_URL}/health" > /dev/null 2>&1; then
    echo "API is ready."
    break
  fi
  sleep 2
  if [ $i -eq 30 ]; then
    echo "API not reachable after 60s. Continuing anyway (events written to disk)."
  fi
done

EVENTS_FILE="${OUTPUT_DIR}/${STORE_ID}_events.jsonl"
REID_CACHE="${OUTPUT_DIR}/${STORE_ID}_reid.pkl"
# Clear previous run
rm -f "${EVENTS_FILE}" "${REID_CACHE}"

LAYOUT_ARG=""
if [ -f "${LAYOUT_FILE}" ]; then
  LAYOUT_ARG="--layout ${LAYOUT_FILE}"
  echo "Using layout: ${LAYOUT_FILE}"
fi

# --- Process Entry Camera ---
ENTRY_CAM=$(find "${VIDEO_DIR}" -iname "*entry*" -o -iname "*CAM_3*" 2>/dev/null | head -1)
if [ -n "${ENTRY_CAM}" ]; then
  echo ""
  echo "--- Processing Entry Camera: ${ENTRY_CAM} ---"
  python pipeline/detect.py \
    --video "${ENTRY_CAM}" \
    --camera-id "CAM_3_ENTRY" \
    --store-id "${STORE_ID}" \
    --output "${EVENTS_FILE}" \
    --api-url "${API_URL}" \
    --device "${DEVICE}" \
    --skip-frames "${SKIP_FRAMES}" \
    --reid-cache "${REID_CACHE}" \
    ${LAYOUT_ARG}
else
  echo "WARNING: No entry camera video found in ${VIDEO_DIR}"
fi

# --- Process Zone Cameras ---
for cam_file in "${VIDEO_DIR}"/CAM_1*.mp4 "${VIDEO_DIR}"/CAM_2*.mp4 \
                "${VIDEO_DIR}"/*zone*.mp4 "${VIDEO_DIR}"/*floor*.mp4; do
  [ -f "${cam_file}" ] || continue
  cam_name=$(basename "${cam_file}" .mp4 | tr ' ' '_' | tr '[:lower:]' '[:upper:]')
  echo ""
  echo "--- Processing Zone Camera: ${cam_file} (${cam_name}) ---"
  python pipeline/detect.py \
    --video "${cam_file}" \
    --camera-id "${cam_name}" \
    --store-id "${STORE_ID}" \
    --output "${EVENTS_FILE}" \
    --api-url "${API_URL}" \
    --device "${DEVICE}" \
    --skip-frames "${SKIP_FRAMES}" \
    --reid-cache "${REID_CACHE}" \
    ${LAYOUT_ARG}
done

# --- Process Billing Camera ---
BILLING_CAM=$(find "${VIDEO_DIR}" -iname "*billing*" -o -iname "*CAM_5*" 2>/dev/null | head -1)
if [ -n "${BILLING_CAM}" ]; then
  echo ""
  echo "--- Processing Billing Camera: ${BILLING_CAM} ---"
  python pipeline/detect.py \
    --video "${BILLING_CAM}" \
    --camera-id "CAM_5_BILLING" \
    --store-id "${STORE_ID}" \
    --output "${EVENTS_FILE}" \
    --api-url "${API_URL}" \
    --device "${DEVICE}" \
    --skip-frames "${SKIP_FRAMES}" \
    --reid-cache "${REID_CACHE}" \
    ${LAYOUT_ARG}
fi

# --- Load POS Transactions ---
POS_FILE=$(find "${VIDEO_DIR}" -iname "*.csv" 2>/dev/null | head -1)
if [ -n "${POS_FILE}" ]; then
  echo ""
  echo "--- Loading POS Transactions: ${POS_FILE} ---"
  curl -sf -X POST "${API_URL}/transactions/ingest" \
    -F "file=@${POS_FILE}" \
    || echo "WARNING: POS transaction upload failed (non-fatal)"
fi

echo ""
echo "============================================="
echo " Pipeline complete."
echo " Events file: ${EVENTS_FILE}"
TOTAL=$(wc -l < "${EVENTS_FILE}" 2>/dev/null || echo "0")
echo " Total events emitted: ${TOTAL}"
echo ""
echo " Sample metrics:"
curl -s "${API_URL}/stores/${STORE_ID}/metrics" | python3 -m json.tool 2>/dev/null || echo "(API not available)"
echo "============================================="
