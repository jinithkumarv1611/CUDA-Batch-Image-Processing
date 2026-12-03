
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>

using namespace std;
using namespace cv;


__global__ void grayscaleKernel(
    unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;


    if(x < width && y < height)
    {
        int index = (y * width + x) * 3;

        unsigned char r = input[index];
        unsigned char g = input[index + 1];
        unsigned char b = input[index + 2];


        output[y * width + x] =
            0.299f * r +
            0.587f * g +
            0.114f * b;
    }
}


int main()
{

    string inputFile = "images/image_1.jpg";
    string outputFile = "output/gray_image.jpg";


    Mat image = imread(inputFile);


    if(image.empty())
    {
        cout << "Image not found" << endl;
        return -1;
    }


    int width = image.cols;
    int height = image.rows;


    size_t rgbSize = width * height * 3;
    size_t graySize = width * height;


    unsigned char *d_input;
    unsigned char *d_output;


    cudaMalloc(&d_input, rgbSize);
    cudaMalloc(&d_output, graySize);


    cudaMemcpy(
        d_input,
        image.data,
        rgbSize,
        cudaMemcpyHostToDevice);


    dim3 block(16,16);

    dim3 grid(
        (width + block.x - 1)/block.x,
        (height + block.y - 1)/block.y);


    grayscaleKernel<<<grid,block>>>(
        d_input,
        d_output,
        width,
        height);


    cudaDeviceSynchronize();


    Mat gray(height,width,CV_8UC1);


    cudaMemcpy(
        gray.data,
        d_output,
        graySize,
        cudaMemcpyDeviceToHost);


    imwrite(outputFile,gray);


    cudaFree(d_input);
    cudaFree(d_output);


    cout<<"Image processed successfully"<<endl;


    return 0;
}
