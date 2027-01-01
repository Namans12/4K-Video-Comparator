#!/bin/bash
# 4K Movie Video Comparator - Quick Installer for Linux/Mac

echo "============================================================"
echo "4K Movie Video Comparator - Installing Dependencies"
echo "============================================================"
echo ""

echo "Installing required Python packages..."
echo "This may take 2-5 minutes depending on your internet speed."
echo ""

pip3 install opencv-contrib-python pymediainfo numpy scikit-image scipy pillow

echo ""
echo "============================================================"
echo "Verifying installation..."
echo "============================================================"
echo ""

python3 check_installation.py

echo ""
echo "============================================================"
echo "Installation complete!"
echo "============================================================"
echo ""
echo "You can now run:"
echo "  1. GUI Version:        python3 video_comparator_gui.py"
echo "  2. Command-Line:       python3 video_comparator.py video1.mkv video2.mkv"
echo "  3. Fast Mode:          python3 video_comparator.py video1.mkv video2.mkv --fast"
echo ""
