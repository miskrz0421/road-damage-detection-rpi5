#!/bin/bash

IMG_WIDTH=4056
IMG_HEIGHT=3040
IMG_QUALITY=95
SHUTTER_SPEED=1000
LOOP_DELAY=1
OUTPUT_DIR="./captures"
METADATA_FILE="$OUTPUT_DIR/metadata.json"

mkdir -p "$OUTPUT_DIR"

FRAME=0
while true
do
    FILENAME="$OUTPUT_DIR/frame_$(printf '%06d' $FRAME).jpg"

    rpicam-still \
        --shutter $SHUTTER_SPEED \
        --quality $IMG_QUALITY \
        --width $IMG_WIDTH \
        --height $IMG_HEIGHT \
        --denoise cdn_hq \
        --metadata "$METADATA_FILE" \
        -t 200 \
        -n \
        -o "$FILENAME"

    FRAME=$((FRAME + 1))
    sleep $LOOP_DELAY
done
