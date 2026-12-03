
# CUDA Batch Image Processing using GPU Accelerated Grayscale Conversion

## Project Overview

This project demonstrates GPU-accelerated batch image processing using CUDA and OpenCV. The application processes a large collection of images by converting RGB images into grayscale images using a custom CUDA kernel running on the NVIDIA GPU.

The main objective of this project is to demonstrate how GPU parallel computing can accelerate image processing tasks by distributing pixel-level operations across thousands of CUDA threads.

The project processes 100 images in a single execution, demonstrating CUDA-based scalable image processing.

---

## Features

- CUDA kernel based image processing
- Batch processing of 100 images
- RGB to grayscale image conversion
- GPU memory allocation and data transfer
- Parallel pixel processing using CUDA threads
- CUDA event-based execution time measurement
- Automatic output image generation
- Execution log generation

---

## Hardware and Software Requirements

### Hardware

- NVIDIA CUDA-capable GPU
- Tested using NVIDIA Tesla T4 GPU
- GPU Memory: 15 GB

### Software

- CUDA Toolkit 13.0
- NVIDIA CUDA Compiler (nvcc)
- OpenCV 4.6.0
- Linux / Google Colab GPU Environment
- C++ Compiler

---

## Project Structure


CUDA-Batch-Image-Processing

│
├── src
│   ├── main.cu
│   └── main_single_image.cu
│
├── images
│   ├── image_1.jpg
│   ├── image_2.jpg
│   └── image_100.jpg
│
├── output
│   ├── gray_1.jpg
│   ├── gray_2.jpg
│   └── gray_100.jpg
│
├── logs
│   └── execution_log.txt
│
├── proof
│   └── execution screenshots and results
│
├── Makefile
│
├── run.sh
│
└── README.md

---

## CUDA Implementation

The application uses a custom CUDA kernel for grayscale image conversion.

The processing flow is:

1. Read image using OpenCV.
2. Allocate memory on GPU.
3. Copy image data from CPU memory to GPU memory.
4. Execute CUDA grayscale conversion kernel.
5. Copy processed image data back to CPU.
6. Save the grayscale output image.

Each CUDA thread processes one pixel of the image independently, allowing thousands of pixels to be processed in parallel.

---

## CUDA Kernel Description

The grayscale conversion kernel performs the following operation:

- Calculates the pixel location using CUDA thread and block indices.
- Reads RGB pixel values.
- Applies grayscale conversion formula.
- Stores the grayscale intensity value.

The GPU uses a two-dimensional grid and block configuration:


Block size : 16 x 16 threads

This allows efficient parallel processing of image pixels.

---

## Compilation

Install OpenCV development libraries:


sudo apt-get install libopencv-dev

Compile the CUDA program using:


nvcc src/main.cu -o batch_processor $(pkg-config --cflags --libs opencv4)

---

## Execution

Run the executable:


./batch_processor images output

The program automatically processes images stored inside the `images` folder and stores the generated grayscale images inside the `output` folder.

---

## Dataset

The project uses a dataset containing:


100 input images

Each image is processed independently using CUDA GPU acceleration.

---

## Results

The program successfully processed:


Total Images Processed: 100

GPU execution measurement:


Total GPU Time: 1.79757 ms

The output folder contains:


gray_1.jpg
gray_2.jpg
...
gray_100.jpg

---

## Execution Log

The application generates a log file:


logs/execution_log.txt

The log contains:

- Individual image processing time
- Total number of images processed
- Total GPU execution time

---

## Challenges Faced

During development, challenges included managing GPU memory allocation, transferring image data between CPU and GPU, and handling multiple image inputs efficiently.

Another challenge was integrating CUDA with OpenCV and ensuring correct compilation using the NVIDIA CUDA compiler.

---

## Learning Outcomes

Through this project, I learned:

- CUDA kernel programming
- GPU memory management
- Parallel image processing techniques
- CUDA timing and performance measurement
- OpenCV and CUDA integration
- Large-scale GPU accelerated data processing

---

## Conclusion

This project successfully demonstrates CUDA-based scalable image processing. By using GPU parallelism, multiple images can be processed efficiently compared to traditional sequential CPU processing. The implementation provides practical experience in CUDA programming, GPU acceleration, and real-world image processing applications.
