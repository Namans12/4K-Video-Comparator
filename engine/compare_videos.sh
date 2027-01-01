#!/bin/bash
# 4K Movie Video Comparator - Linux/Mac Shell Script

echo ""
echo "============================================================"
echo "   4K Movie Video Comparator"
echo "============================================================"
echo ""

# Check if two files were provided
if [ "$#" -ne 2 ]; then
    echo "ERROR: Incorrect number of arguments!"
    echo ""
    echo "USAGE: ./compare_videos.sh video1.mkv video2.mkv"
    echo "   OR: bash compare_videos.sh \"path/to/video1.mkv\" \"path/to/video2.mkv\""
    echo ""
    exit 1
fi

# Check if files exist
if [ ! -f "$1" ]; then
    echo "ERROR: Video 1 not found: $1"
    echo ""
    exit 1
fi

if [ ! -f "$2" ]; then
    echo "ERROR: Video 2 not found: $2"
    echo ""
    exit 1
fi

# Get timestamp for output filenames
timestamp=$(date +"%Y%m%d_%H%M%S")

# Set output filenames
output_json="comparison_${timestamp}.json"
output_txt="comparison_${timestamp}.txt"

echo "Video 1: $(basename "$1")"
echo "Video 2: $(basename "$2")"
echo ""
echo "Output files:"
echo "  - $output_json"
echo "  - $output_txt"
echo ""
echo "Starting comparison..."
echo "This may take several minutes depending on file sizes."
echo ""

# Run the Python comparison script
python3 video_comparator.py "$1" "$2" --output-json "$output_json" --output-text "$output_txt"

# Check if comparison was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "============================================================"
    echo "   Comparison Complete!"
    echo "============================================================"
    echo ""
    echo "Results saved to:"
    echo "  - $output_json"
    echo "  - $output_txt"
    echo ""
    echo "Displaying text report:"
    echo ""
    
    # Display the text report
    cat "$output_txt"
    echo ""
    echo "Full report saved to: $output_txt"
else
    echo ""
    echo "============================================================"
    echo "   ERROR: Comparison Failed!"
    echo "============================================================"
    echo ""
    echo "Please check:"
    echo "  1. Python 3 is installed"
    echo "  2. Required packages are installed: pip3 install -r requirements.txt"
    echo "  3. FFmpeg and MediaInfo are installed"
    echo "  4. Video files are valid and readable"
    echo ""
    exit 1
fi
