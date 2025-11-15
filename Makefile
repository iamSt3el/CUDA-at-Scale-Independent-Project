################################################################################
# Copyright (c) 2019, NVIDIA CORPORATION. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
################################################################################
#
# Makefile project only supported on Mac OS X and Linux Platforms)
#
################################################################################

# Define the compiler and flags
# Try to find CUDA installation
CUDA_PATH ?= /usr/local/cuda
ifeq ($(shell test -d $(CUDA_PATH) && echo yes),yes)
    NVCC = $(CUDA_PATH)/bin/nvcc
else
    NVCC = $(shell which nvcc 2>/dev/null || echo nvcc)
endif

CXX = g++
CXXFLAGS = -std=c++11 -I$(CUDA_PATH)/include -Iinclude
LDFLAGS = -L$(CUDA_PATH)/lib64 -lcudart -lnppc -lnppial -lnppicc -lnppidei -lnppif -lnppig -lnppim -lnppist -lnppisu -lnppitc

# Define directories
SRC_DIR = src
BIN_DIR = bin
DATA_DIR = data
LIB_DIR = lib

# Define source files and target executables
SRC_ROTATION = $(SRC_DIR)/imageRotationNPP.cpp
SRC_BLUR = $(SRC_DIR)/imageBlurCUDA.cu
TARGET_ROTATION = $(BIN_DIR)/imageRotationNPP
TARGET_BLUR = $(BIN_DIR)/imageBlurCUDA

# Define the default rule - build the CUDA blur program
all: $(TARGET_BLUR)

# Build both programs
all_programs: $(TARGET_ROTATION) $(TARGET_BLUR)

# Rule for building the CUDA blur program
$(TARGET_BLUR): $(SRC_BLUR)
	mkdir -p $(BIN_DIR)
	$(NVCC) $(CXXFLAGS) $(SRC_BLUR) -o $(TARGET_BLUR) -lcudart

# Rule for building the rotation program
$(TARGET_ROTATION): $(SRC_ROTATION)
	mkdir -p $(BIN_DIR)
	$(NVCC) $(CXXFLAGS) $(SRC_ROTATION) -o $(TARGET_ROTATION) $(LDFLAGS)

# Rule for running the CUDA blur application
run: $(TARGET_BLUR)
	./$(TARGET_BLUR)

# Rule for running the rotation application
run_rotation: $(TARGET_ROTATION)
	./$(TARGET_ROTATION) --input $(DATA_DIR)/Lena.png --output $(DATA_DIR)/Lena_rotated.png

# Clean up
clean:
	rm -rf $(BIN_DIR)/*

# Installation rule (not much to install, but here for completeness)
install:
	@echo "No installation required."

# Help command
help:
	@echo "Available make commands:"
	@echo "  make              - Build the CUDA image blur program (default)."
	@echo "  make all_programs - Build both blur and rotation programs."
	@echo "  make run          - Run the CUDA blur program."
	@echo "  make run_rotation - Run the image rotation program."
	@echo "  make clean        - Clean up the build files."
	@echo "  make install      - Install the project (if applicable)."
	@echo "  make help         - Display this help message."
