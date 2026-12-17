#ifndef TENSOR_CUH
#define TENSOR_CUH

#pragma once

#include <iostream>
#include <string>
#include <cuda_runtime.h>

namespace cnn 
{
    class Tensor
    {
    private:
        unsigned int batch_;    // N
        unsigned int channels_; // C
        unsigned int height_;   // H
        unsigned int width_;    // W

        float* d_data_ = nullptr; // Con trỏ VRAM trên GPU (Device Pointer)

    public:
        // --- CONSTRUCTORS & DESTRUCTOR ---
        Tensor();
        Tensor(unsigned int batch, unsigned int channels, unsigned int height, unsigned int width);
        Tensor(unsigned int batch, unsigned int channels, unsigned int height, unsigned int width, float val);
        
        // Quản lý bộ nhớ GPU (Tránh Deep Copy vô ý làm lỗi d_data_)
        Tensor(const Tensor&) = delete; // Ngăn sao chép ngoài ý muốn, tránh thay đổi ở một đối tượng ảnh hưởng tới đối tượng còn lại
        Tensor& operator=(const Tensor&) = delete; 

        Tensor(Tensor&& other) noexcept; // Move constructor tạo đối tượng mới bằng cách nhận tài nguyên từ other
        Tensor& operator=(Tensor&& other) noexcept;

        ~Tensor();

        // --- GETTERS & PROPERTIES ---
        unsigned int batch() const;
        unsigned int channels() const;
        unsigned int height() const;
        unsigned int width() const;
        
        std::pair<int, int> shape() const;
        size_t sampleSize() const; // C * H * W
        size_t totalSize() const;  // N * C * H * W

        float* data();
        const float* data() const;

        // --- HOST <-> DEVICE TRANSFERS ---
        void copyFromHost(const float* h_data, size_t host_element_count);
        void copyToHost(float* h_data, size_t host_buffer_size) const;

        // --- UTILITIES ---
        void setZero();
        void printShape(const std::string& name = "Tensor") const;
        void flatten(); // Chuyển về dạng (B,C*W*H,1,1)
        void unflatten(unsigned int target_c, unsigned int target_h, unsigned int target_w); // Ngược lại so với flatten

        // Inline Helper tính chỉ số 1D phẳng trên GPU layout NCHW
        __host__ __device__ inline size_t getIndex(int n, int c, int h, int w) const {
            return static_cast<size_t>(n) * (channels_ * height_ * width_) +
                   static_cast<size_t>(c) * (height_ * width_) +
                   static_cast<size_t>(h) * width_ + w;
        }
    };
}

#endif // TENSOR_CUH