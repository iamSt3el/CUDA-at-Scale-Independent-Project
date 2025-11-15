#!/bin/bash

# Run script for CUDA Image Processing project
# This script builds and runs the main CUDA blur program

echo "CUDA Image Processing - Batch Processing Demo"
echo "==============================================="
echo ""

# Check if CUDA is available
if ! command -v nvcc &> /dev/null; then
    echo "ERROR: nvcc (CUDA compiler) not found in PATH"
    echo "Please install CUDA Toolkit and set up environment variables."
    echo "See INSTALL file for detailed instructions."
    exit 1
fi

echo "CUDA compiler found: $(nvcc --version | grep release)"
echo ""

# Build the program
echo "Building the program..."
make clean
make

if [ $? -ne 0 ]; then
    echo ""
    echo "ERROR: Build failed. Please check the error messages above."
    exit 1
fi

echo ""
echo "Build successful! Running the program..."
echo ""
echo "----------------------------------------"

# Run the program
./bin/imageBlurCUDA

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "Program completed successfully!"
    echo ""
    echo "Check the data/ directory for output files (*.ppm)"
    echo "You can view PPM files with image viewers like GIMP, ImageMagick, or convert them:"
    echo "  convert data/processed_image_000.ppm data/processed_image_000.png"
else
    echo ""
    echo "ERROR: Program execution failed."
    exit 1
fi
