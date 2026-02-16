#!/bin/bash
# Convert AV1 videos to H.264 in parallel for decord compatibility

# Dataset path (pass as argument or use default)
DATASET_PATH="${1:-datasets/}"

# Number of parallel jobs (default: number of CPU cores)
NUM_JOBS="${2:-$(nproc)}"

echo "=== AV1 to H.264 Parallel Conversion ==="
echo "Dataset path: ${DATASET_PATH}"
echo "Parallel jobs: ${NUM_JOBS}"

# Count total videos
TOTAL=$(find "${DATASET_PATH}" -name "*.mp4" | wc -l)
echo "Total videos to convert: ${TOTAL}"
echo ""

# Run conversion in parallel using xargs
find "${DATASET_PATH}" -name "*.mp4" -print0 | \
    xargs -0 -P "${NUM_JOBS}" -I {} bash -c '
        VIDEO_PATH="{}"
        TEMP_OUTPUT="${VIDEO_PATH%.mp4}_h264_temp.mp4"
        if ffmpeg -y -nostdin -i "${VIDEO_PATH}" \
            -c:v libx264 \
            -preset fast \
            -crf 18 \
            -pix_fmt yuv420p \
            -loglevel error \
            "${TEMP_OUTPUT}" 2>/dev/null; then
            mv "${TEMP_OUTPUT}" "${VIDEO_PATH}"
            echo "[OK] ${VIDEO_PATH}"
        else
            rm -f "${TEMP_OUTPUT}"
            echo "[FAILED] ${VIDEO_PATH}"
        fi
    '

echo ""
echo "=== Conversion Complete ==="
