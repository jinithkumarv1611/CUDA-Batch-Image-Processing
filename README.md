# CUDA Batch Image Processing using GPU Accelerated Grayscale Conversion

## Project Overview

This project demonstrates GPU-accelerated batch image processing using CUDA and OpenCV. The application processes multiple RGB images and converts them into grayscale images using a custom CUDA kernel executed on the NVIDIA GPU.

The main objective of this project is to demonstrate how GPU parallel computing improves image processing performance by distributing pixel-level operations across thousands of CUDA threads.

The project processes 100 images in a single execution, demonstrating scalable CUDA-based image processing.

---

## Features

- CUDA kernel-based image processing
- Batch processing of 100 images
- RGB to grayscale image conversion
- GPU memory allocation and data transfer
- Parallel pixel processing using CUDA threads
- CUDA event-based execution time measurement
- Automatic grayscale output generation
- Execution log generation
- Command-line input and output folder support

---

## Hardware and Software Requirements

### Hardware

- NVIDIA CUDA-capable GPU
- Tested using NVIDIA L4 GPU
- GPU Memory: Approximately 23 GB

### Software

- CUDA Toolkit 13.0
- NVIDIA CUDA Compiler (nvcc)
- OpenCV 4.6.0
- Linux / Google Colab GPU Environment
- C++ Compiler

---

## Project Structure

```
CUDA-Batch-Image-Processing

│
├── src
│   ├── main.cu
│   ├── main_backup.cu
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
│   ├── gpu_info.txt
│   ├── cuda_version.txt
│   ├── build_result.txt
│   ├── execution_result.txt
│   └── timing_result.txt
│
├── Makefile
│
├── run.sh
│
├── batch_processor
│
└── README.md
```

---

## CUDA Implementation

The application uses a custom CUDA kernel for grayscale image conversion.

The processing workflow is:

1. Read RGB images using OpenCV.
2. Allocate memory on the GPU.
3. Transfer image data from CPU memory to GPU memory.
4. Execute the CUDA grayscale conversion kernel.
5. Copy processed data back from GPU to CPU.
6. Save the grayscale output image using OpenCV.

Each CUDA thread processes one pixel independently, allowing thousands of pixels to be processed simultaneously using GPU parallelism.

---

## CUDA Kernel Description

The CUDA kernel performs grayscale conversion by:

- Calculating pixel position using CUDA thread and block indices.
- Reading RGB pixel values.
- Applying grayscale conversion formula.
- Storing the calculated grayscale intensity.

The GPU uses a two-dimensional execution configuration:

```
Block Size : 16 x 16 threads
```

This configuration enables efficient parallel processing of image pixels.

---

## Compilation

Install OpenCV development libraries:

```bash
sudo apt-get install libopencv-dev
```

Compile the CUDA program:

```bash
nvcc src/main.cu -o batch_processor $(pkg-config --cflags --libs opencv4)
```

---

## Build Using Makefile

The project supports automated compilation using Makefile.

### Build

```bash
make
```

### Clean Build Files

```bash
make clean
```

### Run Application

```bash
./batch_processor images output
```

---

## Execution

Run the executable with input and output folders:

```bash
./batch_processor images output
```

The program automatically reads images from the `images` directory and stores the generated grayscale images in the `output` directory.

Example:

```
Input:
images/image_1.jpg

Output:
output/gray_1.jpg
```

---

## Dataset

The project uses a dataset containing:

```
100 input images
```

Each image is processed independently using CUDA GPU acceleration.

---

## Performance Results

The program successfully processed:

| Parameter | Result |
|-----------|--------|
| Total Images Processed | 100 |
| Processing Method | CUDA GPU Kernel |
| Block Size | 16 x 16 |
| Total GPU Time | 1.79757 ms |
| Output Images Generated | 100 |

---

## Output

The generated grayscale images are stored in the output directory.

Example:

```
output/
├── gray_1.jpg
├── gray_2.jpg
...
└── gray_100.jpg
```

---

## Execution Log

The application generates a log file:

```
logs/execution_log.txt
```

The log contains:

- Individual image processing time
- Total number of images processed
- Total GPU execution time

Example:

```
Image 100 GPU Time: 0.018496 ms

------------------------------

Total Images Processed: 100

Total GPU Time: 1.79757 ms
```

---

## Challenges Faced

During development, the major challenges included:

- Managing GPU memory allocation and deallocation.
- Transferring image data between CPU and GPU.
- Integrating CUDA with OpenCV.
- Handling multiple image inputs efficiently.
- Configuring CUDA compilation with OpenCV libraries.

---

## Learning Outcomes

Through this project, I learned:

- CUDA kernel programming
- GPU memory management
- Parallel image processing techniques
- CUDA performance measurement
- OpenCV and CUDA integration
- Large-scale GPU accelerated data processing
- Command-line based CUDA application development

---

## Author

**JINITH KUMAR V**

B.E Computer Science Engineering Student

GitHub:

https://github.com/jinithkumarv1611
---

## Conclusion

This project successfully demonstrates CUDA-based scalable image processing using GPU parallelism.

By utilizing CUDA threads, multiple images can be processed efficiently through parallel pixel-level computation. The implementation provides practical experience in CUDA programming, GPU acceleration, memory management, and real-world image processing applications.
