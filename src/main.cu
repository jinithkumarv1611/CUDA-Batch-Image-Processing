#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <chrono>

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



int main(int argc, char *argv[])
{
    if(argc != 3)
{
    cout << "Usage: ./batch_processor <input_folder> <output_folder>" << endl;
    return -1;
}

string inputFolder = argv[1];
string outputFolder = argv[2];

    ofstream log("logs/execution_log.txt");


    int totalImages = 100;


    float totalGPUTime = 0;


    log << "CUDA Batch Image Processing Log\n";
    log << "===============================\n";


    for(int i=1;i<=totalImages;i++)
    {

        string inputPath =
    inputFolder + "/image_" + to_string(i) + ".jpg";

        string outputPath =
    outputFolder + "/gray_" + to_string(i) + ".jpg";


        Mat image = imread(inputPath);


        if(image.empty())
        {
            cout<<"Cannot read "<<inputPath<<endl;
            continue;
        }


        int width=image.cols;
        int height=image.rows;


        size_t rgbSize =
            width * height * 3;


        size_t graySize =
            width * height;


        unsigned char *d_input;
        unsigned char *d_output;



        cudaMalloc(&d_input,rgbSize);

        cudaMalloc(&d_output,graySize);



        cudaMemcpy(
            d_input,
            image.data,
            rgbSize,
            cudaMemcpyHostToDevice);



        dim3 block(16,16);

        dim3 grid(
            (width+block.x-1)/block.x,
            (height+block.y-1)/block.y);



        cudaEvent_t start,stop;

        cudaEventCreate(&start);
        cudaEventCreate(&stop);


        cudaEventRecord(start);


        grayscaleKernel<<<grid,block>>>(
            d_input,
            d_output,
            width,
            height);



        cudaEventRecord(stop);

        cudaEventSynchronize(stop);



        float milliseconds=0;


        cudaEventElapsedTime(
            &milliseconds,
            start,
            stop);



        totalGPUTime += milliseconds;



        Mat gray(height,width,CV_8UC1);


        cudaMemcpy(
            gray.data,
            d_output,
            graySize,
            cudaMemcpyDeviceToHost);



        imwrite(outputPath,gray);



        cudaFree(d_input);
        cudaFree(d_output);



        log<<"Image "
           <<i
           <<" GPU Time: "
           <<milliseconds
           <<" ms\n";


        cout<<"Processed image "
            <<i
            <<"/"
            <<totalImages
            <<endl;
    }



    log<<"------------------------------\n";

    log<<"Total Images Processed: "
       <<totalImages
       <<endl;


    log<<"Total GPU Time: "
       <<totalGPUTime
       <<" ms\n";


    cout<<"\nCompleted processing "
        <<totalImages
        <<" images\n";


    log.close();


    return 0;
}
