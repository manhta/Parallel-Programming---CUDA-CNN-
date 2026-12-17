#include "Tensor.cuh"
#include <limits>
#include <stdexcept>
#include <string>

__global__ void set_constant_kernel(float* data, float val, size_t size) 
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) 
    {
        data[idx] = val;
    }
}

namespace cnn 
{
    // ----------------------------------------------------------
    // 1. CONSTRUCTORS & DESTRUCTOR
    // ----------------------------------------------------------
        Tensor::Tensor(): batch_(0), channels_(0), height_(0), width_(0) {}
        Tensor::Tensor(unsigned int batch_, unsigned int channels_, unsigned int height_, unsigned int width_)
            :batch_(batch_), channels_(channels_), height_(height_), width_(width_) 
        {
            size_t memSize = this->totalSize() * sizeof(float);
            cudaError_t err = cudaMalloc(&this->d_data_, memSize);
            if (err != cudaSuccess) 
            {
                throw std::runtime_error("CUDA Malloc failed");
            }
            this->setZero();
        }
        Tensor::Tensor(unsigned int batch_, unsigned int channels_, unsigned int height_, unsigned int width_, float val)
            :batch_(batch_), channels_(channels_), height_(height_), width_(width_) 
        {
            size_t memSize = this->totalSize() * sizeof(float);
            cudaError_t err = cudaMalloc(&this->d_data_, memSize);
            if (err != cudaSuccess) 
            {
                throw std::runtime_error("CUDA Malloc failed");
            }
            
            int threads = 256;
            int blocks = (this->totalSize() + threads - 1)/threads;
            set_constant_kernel<<<blocks, threads>>>(this->d_data_, val, this->totalSize());
            cudaDeviceSynchronize();
        }

        /*
            Move Constructor
            Quy trình triển khai:
                (1): Nhận các chiều và con trỏ từ other
                (2): Đặt other.d_data_ về nullptr
                (3): Đưa các chiều của other về zero để nó có trạng thái rỗng nhất quán
        */
        Tensor::Tensor(Tensor&& other) noexcept
            :batch_(other.batch_), channels_(other.channels_), height_(other.height_), width_(other.width_), d_data_(other.d_data_)
        {
            other.d_data_ = nullptr;
            other.batch_ = other.channels_ = other.width_ = other.height_ = 0;
        }

        /*
            Move Assignment Operator
            Quy trình triển khai:
                (1): Kiểm tra this và other có phải cùng đối tượng không
                (2): Giải phóng vùng nhớ cũ của this
                (3): Nhận con trỏ và kích thước từ other
                (4): Đưa other về trạng thái rỗng
                (5): Trả về *this
        */
        Tensor& Tensor::operator=(Tensor&& other) noexcept 
        {
            if (this != &other) 
            {
                cudaFree(this->d_data_);
                
                this->batch_ = other.batch_;
                this->channels_ = other.channels_;
                this->height_ = other.height_;
                this->width_ = other.width_;
                this->d_data_ = other.d_data_;
                
                other.d_data_ = nullptr;
                other.batch_ = other.channels_ = other.width_ = other.height_ = 0;
            }
            return *this;    
        }

        Tensor::~Tensor() 
        {
            if (this->d_data_) 
            {
                cudaFree(this->d_data_);
                this->d_data_ = nullptr;
            }
        }

    // ----------------------------------------------------------
    // 2. GETTERS & SETTERS
    // ----------------------------------------------------------
    unsigned int Tensor::batch() const { return this->batch_; }
    unsigned int Tensor::channels() const { return this->channels_; }
    unsigned int Tensor::height() const { return this->height_; }
    unsigned int Tensor::width() const { return this->width_; }
    std::pair<int, int> Tensor::shape() const { return {this->height_, this->width_}; }
    size_t Tensor::sampleSize() const { return this->channels_ * this->height_ * this->width_; }
    size_t Tensor::totalSize() const { return this->batch_ * this->sampleSize(); }    
    float* Tensor::data() {return this->d_data_; }
    const float* Tensor::data() const { return this->d_data_; }

    // ----------------------------------------------------------
    // 3. HOST <-> DEVICE TRANSFERS
    // ----------------------------------------------------------
    void Tensor::copyFromHost(const float* h_data, size_t host_element_count) 
    {
        const size_t counts = this->totalSize();
        if (counts == 0) return;

        if (counts != host_element_count) 
        {
            throw std::invalid_argument("[COPY ERROR]: Host element count must match tensor size");
        }

        const size_t bytes =  counts * sizeof(float);
        if (this->d_data_ == nullptr) 
        {
            cudaError_t alloc_state = cudaMalloc(&this->d_data_, bytes);
            if (alloc_state != cudaSuccess) 
            {
                throw std::runtime_error("[CUDA ERROR]: Device data malloc failed");
            }
        }

        cudaError_t copy_state = cudaMemcpy(this->d_data_, h_data, bytes, cudaMemcpyHostToDevice);
        if (copy_state != cudaSuccess) 
        {
            throw std::runtime_error(std::string("[COPY ERROR]: Copy from host failed: ") + cudaGetErrorString(copy_state));
        }
    }

    void Tensor::copyToHost(float* h_data, size_t host_buffer_size) const
    {
        const size_t counts = this->totalSize();
        if (counts == 0) return;

        if (host_buffer_size < counts) {
            throw std::invalid_argument("[COPY ERROR]: Host buffer is too small");
        }

        if (this->d_data_ == nullptr) {
            throw std::runtime_error("[TENSOR ERROR]: Device memory is not allocated");
        }

        if (counts > std::numeric_limits<size_t>::max() / sizeof(float)) {
            throw std::overflow_error("[COPY ERROR]: Byte count exceeds size_t limit");
        }

        const size_t bytes = this->totalSize() * sizeof(float);
        cudaError_t copy_state = cudaMemcpy(h_data, this->d_data_, bytes, cudaMemcpyDeviceToHost);
        if (copy_state != cudaSuccess) 
        {
            throw std::runtime_error(std::string("[COPY ERROR]: Copy to host failed: ") + cudaGetErrorString(copy_state));
        }
    }

    // ----------------------------------------------------------
    // 3. UTILITIES
    // ----------------------------------------------------------
    void Tensor::setZero() 
    {
        if (this->d_data_ != nullptr && this->totalSize() > 0) 
        {
            cudaMemset(this->d_data_, 0, this->totalSize() * sizeof(float));
        }
    }

    void Tensor::printShape(const std::string& name) const 
    {
        std::cout << name << " Shape: (" << this->batch_ << ", " << this->channels_ << ", " << this->height_ << ", " << this->width_ << ")\n";
    }

    void Tensor::flatten() 
    {
        if (this->totalSize() == 0) return;
        
        this->channels_ = this->channels_ * this->width_ * this->height_;
        this->width_ = 1;
        this->height_ = 1;
    }

    void Tensor::unflatten(unsigned int target_c, unsigned int target_h, unsigned int target_w) 
    {
        size_t current_sample_size = this->sampleSize();
        size_t new_sample_size = target_c*target_h*target_w;

        if (current_sample_size != new_sample_size) 
        {
            throw std::invalid_argument(
                "[TENSOR RESHAPE ERROR]: Target dimensions (" + 
                std::to_string(target_c) + "x" + std::to_string(target_h) + "x" + std::to_string(target_w) + 
                ") do not match current sample size (" + std::to_string(current_sample_size) + ")."
            );
        }

        this->channels_ = target_c;
        this->height_ = target_h;
        this->width_ = target_w;
    }
}