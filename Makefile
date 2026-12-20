NVCC = nvcc
NVCC_FLAGS = -O2 -std=c++17
TARGET = image_processor.exe
SRC = image_processor.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCC_FLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET) -i input_images -o output_images -n 120

clean:
	rm -f $(TARGET)
	rm -rf output_images
