#include "Mnist.cuh"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <ios>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cnn 
{
    namespace 
    {
        constexpr uint32_t kMNISTImageMagic = 2051u;
        constexpr uint32_t kMNISTLabelMagic = 2049u;
        
        bool readExact(std::ifstream& file, char* buffer, size_t byte_count) 
        { 
            const auto max_stream_bytes = static_cast<size_t>(std::numeric_limits<std::streamsize>::max());
            if (byte_count > max_stream_bytes)
            {
                return false;
            }

            const auto expected = static_cast<std::streamsize>(byte_count);
            file.read(buffer, expected);
            return static_cast<bool>(file) && file.gcount() == expected;
        }

        bool noTrailingBytes(std::ifstream& file)
        {
            return file.peek() == std::char_traits<char>::eof() && !file.bad();
        }
    }


    uint32_t MNISTLoader::readData(std::ifstream& file) 
    {
        uint8_t b[4] = {0,0,0,0};
        if (!readExact(file, reinterpret_cast<char*>(b), sizeof(b))) 
        {
            return 0;
        }
        return  (static_cast<uint32_t>(b[0]) << 24) | 
                (static_cast<uint32_t>(b[1]) << 16) |
                (static_cast<uint32_t>(b[2]) << 8)  |
                (static_cast<uint32_t>(b[3]));
    }

    bool MNISTLoader::loadImages(const std::string& images_path, MNISTDataset& dataset) 
    {
        // Bước 1: Mở file
        // Bước 2: Đọc header
        // Bước 3: Đảo byte và kiểm tra
        // Bước 4: Đọc toàn bộ pixel
        // Bước 5: Chuẩn hóa và chuyển dữ liệu vào dataset
        
        std::ifstream file(images_path, std::ios::binary);
        if (!file.is_open()) 
        {
            std::cerr << "[MNIST ERROR]: Cannot open image file: " << images_path << "\n";
            return false;
        }

        uint32_t magic = readData(file);
        uint32_t num_images = readData(file);
        uint32_t rows = readData(file);
        uint32_t cols = readData(file);

        if (!file)
        {
            std::cerr << "[MNIST ERROR]: Failed to read image header: " << images_path << "\n";
            return false;
        }
        
        if (magic != kMNISTImageMagic) 
        {
            std::cerr << "[MNIST ERROR]: Invalid image magic number: " << magic
                      << " (expected " << kMNISTImageMagic << ")\n";
            return false;
        }
        
        if (num_images == 0 || rows == 0 || cols == 0)
        {
            std::cerr << "[MNIST ERROR]: Image dimensions must be non-zero.\n";
            return false;
        }
        
        const size_t max_size = std::numeric_limits<size_t>::max();
        if (static_cast<size_t>(rows) > max_size / cols || static_cast<size_t>(num_images) > max_size / (static_cast<size_t>(rows) * cols))
        {
            std::cerr << "[MNIST ERROR]: Image dimensions overflow size_t.\n";
            return false;
        }

        const size_t total_pixels = static_cast<size_t>(num_images) * rows * cols;
        const std::streampos data_start = file.tellg();
        file.seekg(0, std::ios::end);
        const std::streampos file_end = file.tellg();
        if (data_start == std::streampos(-1) || file_end == std::streampos(-1) || file_end < data_start)
        {
            std::cerr << "[MNIST ERROR]: Failed to determine file size: " << images_path << "\n";
            return false;
        }
        const auto remaining_bytes = static_cast<size_t>(file_end - data_start);
        if (remaining_bytes != total_pixels)
        {
            std::cerr << "[MNIST ERROR]: Pixel byte count mismatch in " << images_path
                      << " (expected " << total_pixels << ", got " << remaining_bytes << ").\n";
            return false;
        }
        file.seekg(data_start);

        std::vector<uint8_t> raw_data(total_pixels);
        if (!readExact(file, reinterpret_cast<char*>(raw_data.data()), total_pixels))
        {
            std::cerr << "[MNIST ERROR]: Truncated image pixel data in: " << images_path << "\n";
            return false;
        }

        if (!noTrailingBytes(file))
        {
            std::cerr << "[MNIST ERROR]: Unexpected trailing bytes in: " << images_path << "\n";
            return false;
        }

        std::vector<float> normalized_data(total_pixels);
        for (size_t i=0; i<raw_data.size();i++) 
        {
            normalized_data[i] = static_cast<float>(raw_data[i])/255.0f;
        } 

        dataset.num_images = num_images;
        dataset.height = rows;
        dataset.width = cols;
        dataset.image = std::move(normalized_data);
        
        return true;
    }

    bool MNISTLoader::loadLabels(const std::string& labels_path, MNISTDataset& dataset) 
    {
        std::ifstream file(labels_path, std::ios::binary);
        if (!file.is_open()) 
        {
            std::cerr << "[MNIST ERROR]: Cannot open labels file: " << labels_path << "\n";
            return false;
        }

        uint32_t magic = readData(file);
        uint32_t num_labels = readData(file);

        if (!file)
        {
            std::cerr << "[MNIST ERROR]: Failed to read labels header: " << labels_path << "\n";
            return false;
        }
        
        if (magic != kMNISTLabelMagic) 
        {
            std::cerr << "[MNIST ERROR]: Invalid labels magic number: " << magic
                      << " (expected " << kMNISTLabelMagic << ")\n";
            return false;
        }
        
        if (num_labels == 0)
        {
            std::cerr << "[MNIST ERROR]: Num of items = 0.\n";
            return false;
        }
        
        const size_t total_size = static_cast<size_t>(num_labels);
        std::vector<uint8_t> labels(total_size);

        if (!readExact(file, reinterpret_cast<char*>(labels.data()), total_size))
        {
            std::cerr << "[MNIST ERROR]: Truncated label data in: " << labels_path << "\n";
            return false;
        }

        if (!noTrailingBytes(file))
        {
            std::cerr << "[MNIST ERROR]: Unexpected trailing bytes in: " << labels_path << "\n";
            return false;
        }

        for (uint8_t label : labels)
        {
            if (label > 9)
            {
                std::cerr << "[MNIST ERROR]: Label out of range [0, 9]: "
                          << static_cast<int>(label) << "\n";
                return false;
            }
        }

        dataset.labels = std::move(labels);
        return true;
    }

    bool MNISTLoader::loadDataset(const std::string& images_path, const std::string& labels_path, MNISTDataset& dataset) 
    {
        MNISTDataset temp;
        if (loadImages(images_path, temp)==false || loadLabels(labels_path, temp)==false) 
        {
            return false;
        }

        if (static_cast<size_t>(temp.num_images) != temp.labels.size()) 
        {
            std::cerr << "[MNIST ERROR]: Image/label count mismatch ("
                      << temp.num_images << " images vs "
                      << temp.labels.size() << " labels).\n";            
            return false;
        }

        dataset = std::move(temp);
        return true;
    }
}