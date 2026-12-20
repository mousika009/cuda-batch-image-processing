// Copyright 2026 Mousika
// GPU-Accelerated Batch Image Processing: Grayscale + Sobel Edge Detection

#include <cuda_runtime.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <string>
#include <vector>

#define CHECK_CUDA(call)                                                   \
  do {                                                                     \
    cudaError_t err = call;                                                \
    if (err != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,     \
              cudaGetErrorString(err));                                    \
      exit(EXIT_FAILURE);                                                  \
    }                                                                      \
  } while (0)

__global__ void RgbToGrayscaleKernel(const unsigned char* input,
                                     unsigned char* gray, int width,
                                     int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < width && y < height) {
    int idx = y * width + x;
    int rgb_idx = idx * 3;
    unsigned char r = input[rgb_idx];
    unsigned char g = input[rgb_idx + 1];
    unsigned char b = input[rgb_idx + 2];
    gray[idx] = static_cast<unsigned char>(0.299f * r + 0.587f * g + 0.114f * b);
  }
}

__global__ void SobelEdgeKernel(const unsigned char* gray,
                                unsigned char* output, int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
    int gx = -gray[(y - 1) * width + (x - 1)] +
             gray[(y - 1) * width + (x + 1)] -
             2 * gray[y * width + (x - 1)] +
             2 * gray[y * width + (x + 1)] -
             gray[(y + 1) * width + (x - 1)] +
             gray[(y + 1) * width + (x + 1)];

    int gy = -gray[(y - 1) * width + (x - 1)] -
             2 * gray[(y - 1) * width + x] -
             gray[(y - 1) * width + (x + 1)] +
             gray[(y + 1) * width + (x - 1)] +
             2 * gray[(y + 1) * width + x] +
             gray[(y + 1) * width + (x + 1)];

    float mag = sqrtf(static_cast<float>(gx * gx + gy * gy));
    output[y * width + x] =
        static_cast<unsigned char>(mag > 255.0f ? 255.0f : mag);
  } else if (x < width && y < height) {
    output[y * width + x] = 0;
  }
}

bool ReadPpm(const std::string& path, std::vector<unsigned char>* data,
             int* width, int* height) {
  FILE* fp = fopen(path.c_str(), "rb");
  if (!fp) return false;

  char magic[3];
  int max_val = 0;
  if (fscanf(fp, "%2s %d %d %d", magic, width, height, &max_val) != 4 ||
      strcmp(magic, "P6") != 0) {
    fclose(fp);
    return false;
  }
  fgetc(fp);

  size_t num_bytes = static_cast<size_t>(*width) * (*height) * 3;
  data->resize(num_bytes);
  size_t read = fread(data->data(), 1, num_bytes, fp);
  fclose(fp);
  return read == num_bytes;
}

bool WritePgm(const std::string& path, const unsigned char* data, int width,
              int height) {
  FILE* fp = fopen(path.c_str(), "wb");
  if (!fp) return false;

  fprintf(fp, "P5\n%d %d\n255\n", width, height);
  size_t num_bytes = static_cast<size_t>(width) * height;
  fwrite(data, 1, num_bytes, fp);
  fclose(fp);
  return true;
}

int main(int argc, char** argv) {
  std::string input_dir = "input_images";
  std::string output_dir = "output_images";
  int max_images = 120;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-i" && i + 1 < argc) {
      input_dir = argv[++i];
    } else if (arg == "-o" && i + 1 < argc) {
      output_dir = argv[++i];
    } else if (arg == "-n" && i + 1 < argc) {
      max_images = atoi(argv[++i]);
    }
  }

  mkdir(output_dir.c_str(), 0755);

  DIR* dir = opendir(input_dir.c_str());
  if (!dir) {
    fprintf(stderr, "Failed to open input directory: %s\n", input_dir.c_str());
    return EXIT_FAILURE;
  }

  std::vector<std::string> files;
  struct dirent* entry;
  while ((entry = readdir(dir)) != nullptr) {
    std::string name = entry->d_name;
    if (name.size() > 4 && name.substr(name.size() - 4) == ".ppm") {
      files.push_back(name);
    }
  }
  closedir(dir);

  if (static_cast<int>(files.size()) > max_images) {
    files.resize(max_images);
  }

  printf("Found %zu PPM images to process on GPU.\n", files.size());

  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  float total_gpu_ms = 0.0f;

  int processed = 0;
  for (const std::string& filename : files) {
    std::vector<unsigned char> h_rgb;
    int width = 0, height = 0;
    if (!ReadPpm(input_dir + "/" + filename, &h_rgb, &width, &height)) {
      continue;
    }

    size_t rgb_bytes = static_cast<size_t>(width) * height * 3;
    size_t gray_bytes = static_cast<size_t>(width) * height;
    std::vector<unsigned char> h_out(gray_bytes);

    unsigned char *d_rgb = nullptr, *d_gray = nullptr, *d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_rgb, rgb_bytes));
    CHECK_CUDA(cudaMalloc(&d_gray, gray_bytes));
    CHECK_CUDA(cudaMalloc(&d_out, gray_bytes));

    CHECK_CUDA(cudaMemcpy(d_rgb, h_rgb.data(), rgb_bytes,
                          cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    CHECK_CUDA(cudaEventRecord(start));
    RgbToGrayscaleKernel<<<grid, block>>>(d_rgb, d_gray, width, height);
    SobelEdgeKernel<<<grid, block>>>(d_gray, d_out, width, height);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    total_gpu_ms += ms;

    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, gray_bytes,
                          cudaMemcpyDeviceToHost));

    std::string out_name =
        output_dir + "/sobel_" + filename.substr(0, filename.size() - 4) + ".pgm";
    WritePgm(out_name, h_out.data(), width, height);

    CHECK_CUDA(cudaFree(d_rgb));
    CHECK_CUDA(cudaFree(d_gray));
    CHECK_CUDA(cudaFree(d_out));
    processed++;
  }

  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));

  printf("Successfully processed %d images.\n", processed);
  printf("Total GPU kernel execution time: %.4f ms\n", total_gpu_ms);
  if (processed > 0) {
    printf("Average GPU time per image: %.4f ms\n", total_gpu_ms / processed);
  }

  return EXIT_SUCCESS;
}
