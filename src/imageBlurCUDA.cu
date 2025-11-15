/*
 * CUDA Image Processing - Gaussian Blur
 *
 * This program demonstrates batch image processing using CUDA.
 * It processes multiple synthetic images with a Gaussian blur filter.
 *
 * The goal is to showcase GPU acceleration for processing large amounts
 * of image data, which is common in enterprise-scale applications.
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// Gaussian blur kernel - applies a 5x5 Gaussian filter
__global__ void gaussianBlurKernel(unsigned char* input, unsigned char* output,
                                    int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // 5x5 Gaussian kernel (normalized)
    float kernel[5][5] = {
        {1.0f/273, 4.0f/273,  7.0f/273,  4.0f/273, 1.0f/273},
        {4.0f/273, 16.0f/273, 26.0f/273, 16.0f/273, 4.0f/273},
        {7.0f/273, 26.0f/273, 41.0f/273, 26.0f/273, 7.0f/273},
        {4.0f/273, 16.0f/273, 26.0f/273, 16.0f/273, 4.0f/273},
        {1.0f/273, 4.0f/273,  7.0f/273,  4.0f/273, 1.0f/273}
    };

    for (int c = 0; c < channels; c++) {
        float sum = 0.0f;

        // Apply convolution
        for (int ky = -2; ky <= 2; ky++) {
            for (int kx = -2; kx <= 2; kx++) {
                int px = min(max(x + kx, 0), width - 1);
                int py = min(max(y + ky, 0), height - 1);
                int idx = (py * width + px) * channels + c;
                sum += input[idx] * kernel[ky + 2][kx + 2];
            }
        }

        int out_idx = (y * width + x) * channels + c;
        output[out_idx] = (unsigned char)min(max(sum, 0.0f), 255.0f);
    }
}

// Simple grayscale conversion kernel
__global__ void grayscaleKernel(unsigned char* input, unsigned char* output,
                                 int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = (y * width + x) * channels;

    if (channels >= 3) {
        // RGB to grayscale: 0.299*R + 0.587*G + 0.114*B
        float gray = 0.299f * input[idx] +
                     0.587f * input[idx + 1] +
                     0.114f * input[idx + 2];
        output[y * width + x] = (unsigned char)gray;
    } else {
        output[y * width + x] = input[idx];
    }
}

// Brightness adjustment kernel
__global__ void brightnessKernel(unsigned char* input, unsigned char* output,
                                  int width, int height, int channels, float factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    for (int c = 0; c < channels; c++) {
        int idx = (y * width + x) * channels + c;
        float val = input[idx] * factor;
        output[idx] = (unsigned char)min(max(val, 0.0f), 255.0f);
    }
}

// Generate synthetic test image
void generateTestImage(unsigned char* image, int width, int height, int channels, int pattern) {
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = (y * width + x) * channels;

            // Create different patterns for different images
            switch (pattern % 5) {
                case 0: // Gradient
                    for (int c = 0; c < channels; c++) {
                        image[idx + c] = (unsigned char)((x + y) % 256);
                    }
                    break;
                case 1: // Checkerboard
                    for (int c = 0; c < channels; c++) {
                        image[idx + c] = ((x / 32 + y / 32) % 2) * 255;
                    }
                    break;
                case 2: // Circles
                    {
                        int cx = width / 2, cy = height / 2;
                        int dist = sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
                        for (int c = 0; c < channels; c++) {
                            image[idx + c] = (dist % 50 < 25) ? 255 : 0;
                        }
                    }
                    break;
                case 3: // Noise-like pattern
                    for (int c = 0; c < channels; c++) {
                        image[idx + c] = (unsigned char)((x * y + pattern) % 256);
                    }
                    break;
                case 4: // Stripes
                    for (int c = 0; c < channels; c++) {
                        image[idx + c] = (y % 32 < 16) ? 255 : 64;
                    }
                    break;
            }
        }
    }
}

// Process a single image
void processImage(unsigned char* h_input, unsigned char* h_output,
                  int width, int height, int channels, const char* operation) {
    size_t imageSize = width * height * channels * sizeof(unsigned char);

    // Allocate device memory
    unsigned char *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, imageSize));
    CUDA_CHECK(cudaMalloc(&d_output, imageSize));

    // Copy input to device
    CUDA_CHECK(cudaMemcpy(d_input, h_input, imageSize, cudaMemcpyHostToDevice));

    // Configure kernel launch parameters
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    // Launch appropriate kernel
    if (strcmp(operation, "blur") == 0) {
        gaussianBlurKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height, channels);
    } else if (strcmp(operation, "grayscale") == 0) {
        unsigned char* d_gray_output;
        CUDA_CHECK(cudaMalloc(&d_gray_output, width * height * sizeof(unsigned char)));
        grayscaleKernel<<<gridSize, blockSize>>>(d_input, d_gray_output, width, height, channels);
        CUDA_CHECK(cudaMemcpy(h_output, d_gray_output, width * height, cudaMemcpyDeviceToHost));
        cudaFree(d_gray_output);
        cudaFree(d_input);
        cudaFree(d_output);
        return;
    } else if (strcmp(operation, "brightness") == 0) {
        brightnessKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height, channels, 1.5f);
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(h_output, d_output, imageSize, cudaMemcpyDeviceToHost));

    // Free device memory
    cudaFree(d_input);
    cudaFree(d_output);
}

// Save image as PPM (simple format, no external libraries needed)
void savePPM(const char* filename, unsigned char* image, int width, int height, int channels) {
    FILE* f = fopen(filename, "wb");
    if (!f) {
        fprintf(stderr, "Error: Cannot open file %s for writing\n", filename);
        return;
    }

    if (channels == 3) {
        fprintf(f, "P6\n%d %d\n255\n", width, height);
        fwrite(image, 1, width * height * 3, f);
    } else {
        fprintf(f, "P5\n%d %d\n255\n", width, height);
        fwrite(image, 1, width * height, f);
    }

    fclose(f);
}

int main(int argc, char** argv) {
    printf("CUDA Image Processing - Batch Processing Demo\n");
    printf("==============================================\n\n");

    // Query GPU properties
    int deviceCount;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));

    if (deviceCount == 0) {
        fprintf(stderr, "Error: No CUDA-capable devices found\n");
        return EXIT_FAILURE;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Using GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("Global Memory: %.2f GB\n\n", prop.totalGlobalMem / 1024.0 / 1024.0 / 1024.0);

    // Image parameters
    const int NUM_IMAGES = 100;  // Process 100 images
    const int WIDTH = 512;
    const int HEIGHT = 512;
    const int CHANNELS = 3;  // RGB

    printf("Processing %d images (%dx%d, %d channels)\n", NUM_IMAGES, WIDTH, HEIGHT, CHANNELS);
    printf("Total data size: %.2f MB\n\n",
           (NUM_IMAGES * WIDTH * HEIGHT * CHANNELS) / 1024.0 / 1024.0);

    // Allocate host memory for images
    size_t imageSize = WIDTH * HEIGHT * CHANNELS * sizeof(unsigned char);
    unsigned char* h_input = (unsigned char*)malloc(imageSize);
    unsigned char* h_output = (unsigned char*)malloc(imageSize);

    if (!h_input || !h_output) {
        fprintf(stderr, "Error: Failed to allocate host memory\n");
        return EXIT_FAILURE;
    }

    // Process images with timing
    clock_t start = clock();

    for (int i = 0; i < NUM_IMAGES; i++) {
        // Generate test image
        generateTestImage(h_input, WIDTH, HEIGHT, CHANNELS, i);

        // Apply Gaussian blur
        processImage(h_input, h_output, WIDTH, HEIGHT, CHANNELS, "blur");

        // Save first few processed images as examples
        if (i < 5) {
            char filename[256];
            snprintf(filename, sizeof(filename), "data/processed_image_%03d.ppm", i);
            savePPM(filename, h_output, WIDTH, HEIGHT, CHANNELS);
        }

        if ((i + 1) % 10 == 0) {
            printf("Processed %d/%d images\n", i + 1, NUM_IMAGES);
        }
    }

    clock_t end = clock();
    double elapsed = ((double)(end - start)) / CLOCKS_PER_SEC;

    printf("\nProcessing complete!\n");
    printf("Total time: %.3f seconds\n", elapsed);
    printf("Average time per image: %.3f ms\n", (elapsed * 1000.0) / NUM_IMAGES);
    printf("Throughput: %.2f images/second\n", NUM_IMAGES / elapsed);
    printf("\nFirst 5 processed images saved to data/ directory (*.ppm format)\n");

    // Cleanup
    free(h_input);
    free(h_output);

    CUDA_CHECK(cudaDeviceReset());

    return EXIT_SUCCESS;
}
