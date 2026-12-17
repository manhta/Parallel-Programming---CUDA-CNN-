#ifndef MNIST_CUH
#define MNIST_CUH

#pragma once

#include "Tensor.cuh"

#include <vector>
#include <string>
#include <cstdint>
#include <fstream>
#include <fstream>

namespace cnn 
{
    struct MNISTDataset 
    {
        uint32_t num_images = 0;
        uint32_t height = 0;
        uint32_t width = 0;
        std::vector<float> image; // Mảng phẳng 1D chứa toàn bộ ảnh (N * H * W), giá trị chuẩn hóa [0.0f, 1.0f]
        std::vector<uint8_t> labels; // Mảng chứa nhãn tương ứng của từng ảnh (giá trị từ 0 đến 9)
    };

    class MNISTLoader
    {
        private:
            static uint32_t readData(std::ifstream& file);
        public:
            // Đọc tệp ảnh (train-images-idx3-ubyte hoặc t10k-images-idx3-ubyte)
            static bool loadImages(const std::string& images_path, MNISTDataset& dataset);

            // Đọc tệp nhãn (train-labels-idx1-ubyte hoặc t10k-labels-idx1-ubyte)
            static bool loadLabels(const std::string& labels_path, MNISTDataset& dataset);

            // Nạp đồng thời cả ảnh và nhãn, đồng thời kiểm tra tính khớp dữ liệu
            static bool loadDataset(const std::string& images_path, const std::string& labels_path, MNISTDataset& dataset);
    };
} 
#endif // MNIST LOADER