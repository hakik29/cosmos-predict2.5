#!/bin/bash
# Convert AV1 videos to H.264 for decord compatibility

set -e

# Dataset path (pass as argument or use default)
DATASET_PATH="${1:-datasets/}"

# Find all mp4 files and convert
echo "=== AV1 to H.264 Conversion ==="
echo "Dataset path: ${DATASET_PATH}"

# Count total videos
TOTAL=$(find "${DATASET_PATH}" -name "*.mp4" | wc -l)
echo "Total videos to convert: ${TOTAL}"
echo ""

# Create temporary directory for backups (optional)
# BACKUP_DIR="${DATASET_PATH}/backup_av1"
# mkdir -p "${BACKUP_DIR}"

COUNT=0
FAILED=0

while read -r VIDEO_PATH; do
    COUNT=$((COUNT + 1))

    # Create temporary output file
    TEMP_OUTPUT="${VIDEO_PATH%.mp4}_h264_temp.mp4"

    echo "[${COUNT}/${TOTAL}] Converting: ${VIDEO_PATH}"

    # Convert AV1 to H.264
    # -c:v libx264: Use H.264 codec
    # -preset fast: Balance between speed and compression
    # -crf 18: High quality (lower = better quality, 18-23 is good range)
    # -pix_fmt yuv420p: Ensure compatibility
    # -y: Overwrite output without asking

    if ffmpeg -y -nostdin -i "${VIDEO_PATH}" \
        -c:v libx264 \
        -preset fast \
        -crf 18 \
        -pix_fmt yuv420p \
        -loglevel error \
        "${TEMP_OUTPUT}"; then

        # Replace original with converted file
        mv "${TEMP_OUTPUT}" "${VIDEO_PATH}"
        echo "  [OK] Converted successfully"
    else
        echo "  [FAILED] Conversion failed: ${VIDEO_PATH}"
        FAILED=$((FAILED + 1))
        rm -f "${TEMP_OUTPUT}"
    fi
done < <(find "${DATASET_PATH}" -name "*.mp4")

echo ""
echo "=== Conversion Complete ==="
echo "Total: ${TOTAL}, Failed: ${FAILED}"
