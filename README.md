# Nhóm 8: Song song hoá mô hình CNN trong bài toán phân loại bộ dữ liệu MNIST

Dự án xây dựng hoàn chỉnh một mạng **Convolutional Neural Network (CNN)** từ bằng C++ và **CUDA Runtime**. Toàn bộ cơ chế quản lý bộ nhớ VRAM, lan truyền tiến (Forward), lan truyền ngược (Backward), cập nhật trọng số (SGD) và đo lường hiệu năng GPU đều được thiết kế và tối ưu trực tiếp trên nhân CUDA.

---

## 1. Tổng quan dự án
Dự án xây dựng một mạng nơ-ron tích chập (Convolutional Neural Network) bằng ngôn ngữ C++17 và CUDA, không sử dụng thư viện học sâu hay đại số tuyến tính GPU nào được cung cấp sẵn. Toàn bộ hệ thống được thiết kế theo kiến trúc mô-đun, bao gồm lớp Tensor quản lý bộ nhớ VRAM theo định dạng NCHW, bộ nạp dữ liệu nhị phân MNISTLoader/DataLoader, cùng đầy đủ các tầng tính toán lan truyền tiến và lan truyền ngược trên GPU. Khi huấn luyện và kiểm thử thực tế trên toàn bộ bộ dữ liệu MNIST (60,000 ảnh huấn luyện và 10,000 ảnh kiểm thử) qua 5 epochs, mô hình đạt độ chính xác 98.74% trên tập kiểm thử, đồng thời đạt mức tăng tốc tính toán thuần 15.70x và toàn pipeline 11.23x so với thực thi tuần tự trên CPU (tỉ lệ song song hóa đạt 97.30% theo phân tích Định luật Amdahl).

## 2. Cấu trúc và quản lý thư mục

Dự án được tổ chức theo mô hình C++/CUDA chuẩn, tách biệt rõ ràng giữa giao diện (`.cuh`), cài đặt kernel (`.cu`), dữ liệu đầu vào (`data/`), mã nguồn biên dịch (`build/`) và kết quả thực nghiệm (`results/`):

```text
Parallel Programming/
├── CMakeLists.txt            
├── include/                    
│   ├── Tensor.cuh
│   ├── Layer.cuh
│   ├── CudaUtils.cuh
│   ├── Mnist.cuh
│   ├── DataLoader.cuh
│   ├── ReLU.cuh
│   ├── Linear.cuh
│   ├── Loss.cuh
│   ├── Sequential.cuh
│   ├── Conv2D.cuh
│   ├── MaxPool2D.cuh
│   └── Flatten.cuh
├── src/                        # Chứa mã nguồn cài đặt CUDA kernels (.cu) và script Python
│   ├── Tensor.cu
│   ├── CudaUtils.cu
│   ├── Mnist.cu
│   ├── DataLoader.cu
│   ├── ReLU.cu
│   ├── Linear.cu
│   ├── Loss.cu
│   ├── Sequential.cu
│   ├── Conv2D.cu
│   ├── MaxPool2D.cu
│   ├── Flatten.cu
│   ├── main.cu                 # Chương trình train/test toàn bộ MNIST & đo thông số Amdahl              
│   └── plot_amdahl.py          # Script Python vẽ biểu đồ Amdahl & Amdahl Effect
├── data/                       # Chứa bộ dữ liệu MNIST định dạng nhị phân IDX gốc
│   ├── train-images-idx3-ubyte
│   ├── train-labels-idx1-ubyte
│   ├── t10k-images-idx3-ubyte
│   └── t10k-labels-idx1-ubyte
├── results/                    # Chứa toàn bộ log kết quả, thông số đo đạc và biểu đồ
```

**Cách quản lý trong `CMakeLists.txt`**:
- Biên dịch với chuẩn **C++17 / CUDA 17**, tối ưu `-O3 --use_fast_math -lineinfo` và chỉ liên kết với `CUDA::cudart`.

---

## 3. Bảng Các Thành Phần & Chức Năng

Thành phần | File liên quan | Chức năng chính & Kỹ thuật CUDA |
|---|---|---|
`Tensor` | `include/Tensor.cuh`, `src/Tensor.cu` | Quản lý vùng nhớ VRAM theo layout `NCHW`, cơ chế *move-only* (cấm copy ngầm), hỗ trợ truyền Host $\leftrightarrow$ Device và `flatten`/`unflatten` $O(1)$. |
`Layer` | `include/Layer.cuh` | Lớp trừu tượng cơ sở quy định giao diện `forward`, `backward`, `hasParameters()` và con trỏ thông minh `LayerPtr`. |
`MNISTLoader` | `include/Mnist.cuh`, `src/Mnist.cu` | Đọc file nhị phân IDX Big-Endian từ thư mục `data/`, kiểm tra header/kích thước và chuẩn hóa pixel về `[0.0f, 1.0f]`. |
`DataLoader` | `include/DataLoader.cuh`, `src/DataLoader.cu` | Trộn ngẫu nhiên (shuffle), gom mini-batch kích thước `B` và đẩy lên GPU `Tensor` shape `(B, 1, 28, 28)`. |
`ReLU` | `include/ReLU.cuh`, `src/ReLU.cu` | Kích hoạt phi tuyến $\max(0, x)$ không rẽ nhánh (`fmaxf`, predicated select) tránh warp divergence, cache input cho backward. |
`Linear` | `include/Linear.cuh`, `src/Linear.cu` | Tầng kết nối đầy đủ (Fully Connected), khởi tạo trọng số He Normal, nhân ma trận bằng Tiled GEMM cho cả Forward và Backward ($dX, dW, db$). |
`CrossEntropyLoss` | `include/Loss.cuh`, `src/Loss.cu` | Gộp **Softmax + Cross-Entropy** dùng Log-Sum-Exp trick chống tràn số, tối ưu `max`/`sum` bằng **Warp Shuffle (`__shfl_xor_sync`)**. |
`Sequential` | `include/Sequential.cuh`, `src/Sequential.cu` | Điều phối `forward`/`backward` tuần tự qua danh sách `LayerPtr` bằng *move semantics*, kèm chế độ `Profiled` đo từng layer bằng `cudaEvent_t`. |
|`Conv2D` | `include/Conv2D.cuh`, `src/Conv2D.cu` | Tích chập 2D cài đặt theo kiến trúc **Batched `im2col` + Tiled GEMM + `col2im`**, khởi tạo He Normal, cập nhật trọng số SGD. |
|`MaxPool2D` | `include/MaxPool2D.cuh`, `src/MaxPool2D.cu` | Giảm chiều không gian $2 \times 2$, lưu chỉ số `argmax` (`int* d_max_indices_`) để định tuyến gradient chính xác về phần tử cực đại khi backward. |
 `Flatten` | `include/Flatten.cuh`, `src/Flatten.cu` | Chuyển tiếp tensor 4D `(B, C, H, W)` sang `(B, C*H*W, 1, 1)` ở Forward và khôi phục shape gốc bằng `unflatten` ở Backward. |
---

## 4. Tổng Quan Bộ Dữ Liệu MNIST & Cách Đọc Bằng C++

### Tổng quan bộ dữ liệu MNIST
**MNIST** là bộ dữ liệu chuẩn gồm **70,000 ảnh chữ số viết tay (0–9)** đơn sắc (grayscale), mỗi ảnh có kích thước $28 \times 28$ pixel (784 giá trị cường độ sáng từ `0` đến `255`):
- **Tập huấn luyện (Train)**: 60,000 ảnh và nhãn tương ứng.
- **Tập kiểm thử (Test)**: 10,000 ảnh và nhãn tương ứng.

### Dữ liệu trong thư mục `data/`
Toàn bộ dữ liệu gốc được đặt trong thư mục **`data/`** gồm 4 tệp định dạng nhị phân **IDX**:
- `data/train-images-idx3-ubyte`: 60,000 ảnh huấn luyện.
- `data/train-labels-idx1-ubyte`: 60,000 nhãn huấn luyện.
- `data/t10k-images-idx3-ubyte`: 10,000 ảnh kiểm thử.
- `data/t10k-labels-idx1-ubyte`: 10,000 nhãn kiểm thử.
---

## 5. Hướng Dẫn Biên Dịch & Chạy Thử Nghiệm

Trong môi trường Linux / WSL2 đã cài CUDA Toolkit và CMake:

```bash
# 1. Biên dịch dự án
cd build
cmake ..
make -j4

# 2. Chạy huấn luyện & kiểm thử toàn bộ MNIST + đo đạc thông số Amdahl
cd ..
./build/cnn_cuda_pure

# 3. Vẽ biểu đồ Định luật Amdahl & Hiệu ứng Amdahl từ file kết quả
python3 src/plot_amdahl.py
```

---

## 6. Kết Quả Huấn Luyện & Kiểm Thử (Full MNIST)

Cấu hình mạng sử dụng:
`Conv2D(1→16, 3×3, pad=1) → ReLU → MaxPool2D(2×2) → Conv2D(16→32, 3×3, pad=1) → ReLU → MaxPool2D(2×2) → Flatten(1568) → Linear(1568→128) → ReLU → Linear(128→10)`

### Tiến trình huấn luyện (60,000 ảnh × 5 Epochs, `batch_size = 64`, `lr = 0.05`, SGD)

| Epoch | Avg Loss | Train Accuracy | Thời gian (ms) |
| :---: | :---: | :---: | :---: |
| 1 | `0.2148` | `93.33%` | `23,076.97` |
| 2 | `0.0738` | `97.71%` | `22,214.72` |
| 3 | `0.0524` | `98.36%` | `21,724.30` |
| 4 | `0.0422` | `98.68%` | `20,981.73` |
| 5 | `0.0352` | `98.88%` | `18,484.64` |

### Kết quả kiểm thử trên toàn bộ tập Test (10,000 ảnh)
- **Test Loss**: `0.0407`
- **Test Accuracy**: **`98.74%` (`9874 / 10000`)**
- **Thời gian đánh giá tập Test**: `1,017.56 ms`
---

## 7. Phân Tích Định Luật Amdahl & Hiệu Ứng Amdahl

Toàn bộ dữ liệu đo đạc chi tiết được lưu tại [`results/amdahl_metrics.txt`](results/amdahl_metrics.txt).

### 7.1. Phân rã thời gian Pipeline & Từng Layer trên GPU

| Thành phần / Layer | Forward (ms) | Backward (ms) | Tổng (ms) | Tỉ trọng GPU |
| :--- | :---: | :---: | :---: | :---: |
| `Conv2D_1 (1->16, 3x3)` | `6,544.04` | `19,517.47` | `26,061.51` | `35.01%` |
| `ReLU_1` | `5,223.36` | `4,848.53` | `10,071.89` | `13.53%` |
| `MaxPool2D_1 (2x2)` | `580.86` | `4,621.51` | `5,202.38` | `6.99%` |
| `Conv2D_2 (16->32, 3x3)` | `4,876.23` | `8,572.37` | `13,448.60` | `18.07%` |
| `ReLU_2` | `4,499.41` | `4,242.89` | `8,742.30` | `11.74%` |
| `MaxPool2D_2 (2x2)` | `475.72` | `3,726.65` | `4,202.36` | `5.65%` |
| `Flatten (32x7x7->1568)` | `484.02` | `335.81` | `819.83` | `1.10%` |
| `Linear_1 (1568->128)` | `1,204.61` | `1,246.67` | `2,451.28` | `3.29%` |
| `ReLU_3` | `506.42` | `336.70` | `843.13` | `1.13%` |
| `Linear_2 (128->10)` | `456.93` | `734.50` | `1,191.42` | `1.60%` |
| `CrossEntropyLoss` | `830.76` | `569.86` | `1,400.62` | `1.88%` |
| **Tổng GPU Compute** | — | — | **`74,435.33`** | **`100.00%`** |

- **Phần tuần tự trên CPU (`T_serial_total`)**: `32,461.77 ms` (gồm đọc đĩa `414.55 ms`, chuẩn bị batch + H2D `1,873.37 ms`, tính accuracy D2H `527.10 ms`, và chi phí vòng lặp/đồng bộ host `29,646.75 ms`).
- **Tổng thời gian pipeline GPU (`T_gpu_pipeline_total`)**: `106,897.09 ms` (~106.9 giây).

### 7.2. Đối chiếu CPU tuần tự & Thông số Định luật Amdahl

Định luật Amdahl phát biểu giới hạn tăng tốc $S(p)$ khi song song hóa tỉ lệ $f$ của chương trình trên $p$ bộ xử lý:

$$S(p) = \frac{1}{(1 - f) + \dfrac{f}{p}}, \qquad S_{\max} = \lim_{p \to \infty} S(p) = \frac{1}{1 - f}$$

Từ phép đo thực tế (CPU tuần tự đo trên 5 batch = 320 ảnh đạt `249.1010 ms/batch`, ngoại suy cho 4,690 batch đạt `1,168,283.84 ms` tính toán thuần và `1,200,745.61 ms` tổng pipeline):
- **Tăng tốc tính toán thuần (Pure Compute Speedup)**: **`15.70x`** (`249.10 ms/batch` $\to$ `15.87 ms/batch`).
- **Tỉ lệ song song hóa ($f$)**: **`0.972965` (`97.30%`)**.
- **Tỉ lệ tuần tự ($1 - f$)**: **`0.027035` (`2.70%`)**.
- **Ngưỡng tăng tốc tối đa lý thuyết ($S_{\max}$)**: **`36.99x`**.
- **Tăng tốc thực tế toàn pipeline ($S_{\text{actual}}$)**: **`11.23x`** (tương ứng độ song song hiệu dụng $p_{\text{eff}} = 15.70$).

### 7.3. Biểu đồ Phân tích Định luật Amdahl & Hiệu ứng Amdahl
Biểu đồ **Hiệu ứng Amdahl (Amdahl Effect)** minh họa tác động của kích thước bài toán $n$ (số lượng ảnh MNIST) lên khả năng mở rộng:
- Với **$n = 60,000$** (toàn bộ tập Train), khối lượng tính toán song song áp đảo chi phí khởi tạo/đồng bộ cố định nên đường tăng tốc bám gần đường tuyến tính hơn.
- Khi giảm kích thước xuống **$n = 10,000$** (tập Test) hoặc **$n = 1,000$** (tập con nhỏ), chi phí tuần tự và đồng bộ giữa các nhân chiếm tỉ trọng ngày càng lớn, khiến đường tăng tốc bão hòa sớm hoặc suy giảm khi tăng số bộ xử lý.

![Illustration of the Amdahl Effect](results/amdahl_effect.png)
