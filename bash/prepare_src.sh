#!/bin/bash

OUTPUT_ZIP="src.zip"
FOLDERS=("src" "requirements.txt")

if ! command -v zip >/dev/null 2>&1; then
    echo "Error: 'zip' is not installed. Install it with:"
    echo "  sudo apt install zip"
    exit 1
fi

# Remove existing archive if it already exists
if [ -f "$OUTPUT_ZIP" ]; then
    echo "Removing existing archive: $OUTPUT_ZIP"
    rm -f "$OUTPUT_ZIP"
fi

echo "Creating ZIP archive: $OUTPUT_ZIP"
echo "Including: ${FOLDERS[@]}"

# Create ZIP archive, preserving structure
zip -r "$OUTPUT_ZIP" "${FOLDERS[@]}" >/dev/null

echo "Done! Created $OUTPUT_ZIP"
