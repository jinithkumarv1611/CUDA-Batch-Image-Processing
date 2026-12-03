
NVCC = nvcc

TARGET = batch_processor

SOURCE = src/main.cu

OPENCV_FLAGS = $(shell pkg-config --cflags --libs opencv4)


all:
	$(NVCC) $(SOURCE) -o $(TARGET) $(OPENCV_FLAGS)


clean:
	rm -f $(TARGET)
	rm -rf output/*
	rm -f logs/execution_log.txt


run:
	./$(TARGET)
