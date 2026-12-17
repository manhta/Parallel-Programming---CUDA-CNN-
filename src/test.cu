#include "Mnist.cuh"

#include <filesystem>
#include <iostream>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace
{
    std::string resolveDataDir()
    {
        if (std::filesystem::exists("./data/train-images-idx3-ubyte"))
        {
            return "./data";
        }
        if (std::filesystem::exists("../data/train-images-idx3-ubyte"))
        {
            return "../data";
        }
        return "./data";
    }
}

int main(int argc, char** argv)
{
    const bool save_only = (argc > 1 && std::string(argv[1]) == "--save-only");
    const std::string data_dir = resolveDataDir();
    const std::string images_path = data_dir + "/train-images-idx3-ubyte";
    const std::string labels_path = data_dir + "/train-labels-idx1-ubyte";

    // 1. Nạp toàn bộ dữ liệu ảnh và nhãn MNIST
    cnn::MNISTDataset dataset;
    if (!cnn::MNISTLoader::loadDataset(images_path, labels_path, dataset))
    {
        std::cerr << "[TEST ERROR]: Khong the nap du lieu MNIST!\n";
        return 1;
    }

    std::cout << "Nap thanh cong MNIST dataset!\n";
    std::cout << "  - So luong anh : " << dataset.num_images << "\n";
    std::cout << "  - Kich thuoc   : " << dataset.height << " x " << dataset.width << "\n";
    std::cout << "  - So luong nhan: " << dataset.labels.size() << "\n";

    // 2. Lấy ảnh đầu tiên (index = 0) và nhãn tương ứng
    constexpr size_t kImageIndex = 0;
    const int label = static_cast<int>(dataset.labels[kImageIndex]);
    const std::string label_text = "Label: " + std::to_string(label);
    std::cout << "  - Anh #" << kImageIndex << " -> " << label_text << "\n";

    // 3. Tạo cv::Mat từ dữ liệu float [0.0f, 1.0f] của ảnh đầu tiên
    const size_t pixels_per_image = static_cast<size_t>(dataset.height) * dataset.width;
    float* first_img_ptr = dataset.image.data() + kImageIndex * pixels_per_image;

    cv::Mat img_float(
        static_cast<int>(dataset.height),
        static_cast<int>(dataset.width),
        CV_32FC1,
        first_img_ptr
    );

    // Chuyển về 8-bit [0, 255] và phóng to 10x (280x280) giữ nguyên pixel sắc nét
    cv::Mat img_u8;
    img_float.convertTo(img_u8, CV_8UC1, 255.0);

    cv::Mat img_resized;
    cv::resize(img_u8, img_resized, cv::Size(280, 280), 0.0, 0.0, cv::INTER_NEAREST);

    // Chuyển sang ảnh màu BGR và thêm thanh tiêu đề phía trên để hiển thị nhãn dạng text
    cv::Mat display;
    cv::cvtColor(img_resized, display, cv::COLOR_GRAY2BGR);

    constexpr int kBannerHeight = 44;
    cv::copyMakeBorder(
        display,
        display,
        kBannerHeight, 0, 0, 0,
        cv::BORDER_CONSTANT,
        cv::Scalar(30, 30, 30)
    );

    cv::putText(
        display,
        label_text,
        cv::Point(12, 30),
        cv::FONT_HERSHEY_SIMPLEX,
        0.9,
        cv::Scalar(0, 255, 128),
        2,
        cv::LINE_AA
    );

    // 4. Hiển thị bằng OpenCV (hoặc lưu file PNG nếu chạy --save-only / môi trường không có GUI)
    if (save_only)
    {
        const std::string out_file = "mnist_sample_0.png";
        cv::imwrite(out_file, display);
        std::cout << "Da luu anh kiem chung tai: " << out_file << "\n";
        return 0;
    }

    try
    {
        cv::imshow("MNIST First Image", display);
        std::cout << "Nhan phim bat ky tren cua so anh de dong...\n";
        cv::waitKey(0);
        cv::destroyAllWindows();
    }
    catch (const cv::Exception& ex)
    {
        std::cerr << "[GUI WARNING]: Khong the mo cua so OpenCV (" << ex.what() << ")\n";
        const std::string out_file = "mnist_sample_0.png";
        cv::imwrite(out_file, display);
        std::cerr << "Da luu anh thay the tai: " << out_file << "\n";
    }

    return 0;
}
