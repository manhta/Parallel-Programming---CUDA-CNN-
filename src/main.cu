#include "Conv2D.cuh"
#include "CudaUtils.cuh"
#include "DataLoader.cuh"
#include "Flatten.cuh"
#include "Linear.cuh"
#include "Loss.cuh"
#include "MaxPool2D.cuh"
#include "Mnist.cuh"
#include "ReLU.cuh"
#include "Sequential.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;

static double elapsedMs(Clock::time_point t0, Clock::time_point t1)
{
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ============================================================================
// Pure CPU Sequential Reference (1 Conv+ReLU+Pool -> Conv+ReLU+Pool -> FC+ReLU -> FC+CE)
// Used to measure single-core CPU compute time for Amdahl's Law baseline.
// ============================================================================
static double benchmarkCpuSequentialPerBatchMs(const cnn::MNISTDataset& train_ds,
                                               size_t batch_size,
                                               size_t num_batches_to_bench)
{
    const int B = static_cast<int>(batch_size);
    const int H = 28, W = 28;
    const int C1 = 16, C2 = 32, FC1 = 128, K_CLASSES = 10;

    // Allocate CPU buffers matching exact CNN architecture
    std::vector<float> w_c1(C1 * 1 * 3 * 3, 0.01f), b_c1(C1, 0.0f);
    std::vector<float> dw_c1(w_c1.size(), 0.0f), db_c1(C1, 0.0f);
    std::vector<float> w_c2(C2 * C1 * 3 * 3, 0.01f), b_c2(C2, 0.0f);
    std::vector<float> dw_c2(w_c2.size(), 0.0f), db_c2(C2, 0.0f);
    std::vector<float> w_fc1(C2 * 7 * 7 * FC1, 0.01f), b_fc1(FC1, 0.0f);
    std::vector<float> dw_fc1(w_fc1.size(), 0.0f), db_fc1(FC1, 0.0f);
    std::vector<float> w_fc2(FC1 * K_CLASSES, 0.01f), b_fc2(K_CLASSES, 0.0f);
    std::vector<float> dw_fc2(w_fc2.size(), 0.0f), db_fc2(K_CLASSES, 0.0f);

    std::vector<float> out_c1(B * C1 * 28 * 28);
    std::vector<float> out_p1(B * C1 * 14 * 14);
    std::vector<int> idx_p1(B * C1 * 14 * 14);
    std::vector<float> out_c2(B * C2 * 14 * 14);
    std::vector<float> out_p2(B * C2 * 7 * 7);
    std::vector<int> idx_p2(B * C2 * 7 * 7);
    std::vector<float> out_fc1(B * FC1);
    std::vector<float> out_fc2(B * K_CLASSES);

    std::vector<float> g_fc2(B * K_CLASSES);
    std::vector<float> g_fc1(B * FC1);
    std::vector<float> g_p2(B * C2 * 7 * 7);
    std::vector<float> g_c2(B * C2 * 14 * 14);
    std::vector<float> g_p1(B * C1 * 14 * 14);
    std::vector<float> g_c1(B * C1 * 28 * 28);

    auto conv_fwd = [](const float* in, const float* w, const float* b, float* out,
                       int B, int Cin, int H, int W, int Cout) {
        for (int n = 0; n < B; ++n)
            for (int co = 0; co < Cout; ++co)
                for (int h = 0; h < H; ++h)
                    for (int wi = 0; wi < W; ++wi)
                    {
                        float s = b[co];
                        for (int ci = 0; ci < Cin; ++ci)
                            for (int u = 0; u < 3; ++u)
                                for (int v = 0; v < 3; ++v)
                                {
                                    int hi = h - 1 + u, wj = wi - 1 + v;
                                    if (hi >= 0 && hi < H && wj >= 0 && wj < W)
                                        s += in[((n * Cin + ci) * H + hi) * W + wj] *
                                             w[((co * Cin + ci) * 3 + u) * 3 + v];
                                }
                        float relu = s > 0.0f ? s : 0.0f; // fused ReLU
                        out[((n * Cout + co) * H + h) * W + wi] = relu;
                    }
    };

    auto pool_fwd = [](const float* in, float* out, int* idx, int B, int C, int H, int W) {
        int Ho = H / 2, Wo = W / 2;
        for (int n = 0; n < B; ++n)
            for (int c = 0; c < C; ++c)
                for (int ho = 0; ho < Ho; ++ho)
                    for (int wo = 0; wo < Wo; ++wo)
                    {
                        float best = -1e30f;
                        int best_i = -1;
                        for (int u = 0; u < 2; ++u)
                            for (int v = 0; v < 2; ++v)
                            {
                                int pos = ((n * C + c) * H + (ho * 2 + u)) * W + (wo * 2 + v);
                                if (in[pos] > best) { best = in[pos]; best_i = pos; }
                            }
                        int opos = ((n * C + c) * Ho + ho) * Wo + wo;
                        out[opos] = best;
                        idx[opos] = best_i;
                    }
    };

    auto conv_bwd = [](const float* in, const float* w, const float* dy,
                       float* dx, float* dw, float* db,
                       int B, int Cin, int H, int W, int Cout) {
        std::fill(dx, dx + B * Cin * H * W, 0.0f);
        std::fill(dw, dw + Cout * Cin * 9, 0.0f);
        std::fill(db, db + Cout, 0.0f);
        for (int n = 0; n < B; ++n)
            for (int co = 0; co < Cout; ++co)
                for (int h = 0; h < H; ++h)
                    for (int wi = 0; wi < W; ++wi)
                    {
                        float g = dy[((n * Cout + co) * H + h) * W + wi];
                        db[co] += g;
                        for (int ci = 0; ci < Cin; ++ci)
                            for (int u = 0; u < 3; ++u)
                                for (int v = 0; v < 3; ++v)
                                {
                                    int hi = h - 1 + u, wj = wi - 1 + v;
                                    if (hi >= 0 && hi < H && wj >= 0 && wj < W)
                                    {
                                        int in_p = ((n * Cin + ci) * H + hi) * W + wj;
                                        int w_p = ((co * Cin + ci) * 3 + u) * 3 + v;
                                        dw[w_p] += g * in[in_p];
                                        dx[in_p] += g * w[w_p];
                                    }
                                }
                    }
    };

    auto t_start = Clock::now();
    for (size_t b = 0; b < num_batches_to_bench; ++b)
    {
        const float* x = train_ds.image.data() + b * B * H * W;
        const uint8_t* y = train_ds.labels.data() + b * B;

        // Forward
        conv_fwd(x, w_c1.data(), b_c1.data(), out_c1.data(), B, 1, 28, 28, C1);
        pool_fwd(out_c1.data(), out_p1.data(), idx_p1.data(), B, C1, 28, 28);
        conv_fwd(out_p1.data(), w_c2.data(), b_c2.data(), out_c2.data(), B, C1, 14, 14, C2);
        pool_fwd(out_c2.data(), out_p2.data(), idx_p2.data(), B, C2, 14, 14);

        const int F_IN = C2 * 7 * 7;
        for (int n = 0; n < B; ++n)
            for (int j = 0; j < FC1; ++j)
            {
                float s = b_fc1[j];
                for (int k = 0; k < F_IN; ++k) s += out_p2[n * F_IN + k] * w_fc1[k * FC1 + j];
                out_fc1[n * FC1 + j] = s > 0.0f ? s : 0.0f;
            }
        for (int n = 0; n < B; ++n)
            for (int j = 0; j < K_CLASSES; ++j)
            {
                float s = b_fc2[j];
                for (int k = 0; k < FC1; ++k) s += out_fc1[n * FC1 + k] * w_fc2[k * K_CLASSES + j];
                out_fc2[n * K_CLASSES + j] = s;
            }

        // Softmax + CE Backward
        for (int n = 0; n < B; ++n)
        {
            float mx = -1e30f;
            for (int j = 0; j < K_CLASSES; ++j) mx = std::max(mx, out_fc2[n * K_CLASSES + j]);
            float sum = 0.0f;
            for (int j = 0; j < K_CLASSES; ++j)
            {
                g_fc2[n * K_CLASSES + j] = std::exp(out_fc2[n * K_CLASSES + j] - mx);
                sum += g_fc2[n * K_CLASSES + j];
            }
            for (int j = 0; j < K_CLASSES; ++j)
            {
                float p = g_fc2[n * K_CLASSES + j] / sum;
                g_fc2[n * K_CLASSES + j] = (p - (j == y[n] ? 1.0f : 0.0f)) / static_cast<float>(B);
            }
        }

        // FC2 Backward
        std::fill(g_fc1.begin(), g_fc1.end(), 0.0f);
        std::fill(dw_fc2.begin(), dw_fc2.end(), 0.0f);
        for (int n = 0; n < B; ++n)
            for (int k = 0; k < FC1; ++k)
                for (int j = 0; j < K_CLASSES; ++j)
                {
                    float g = g_fc2[n * K_CLASSES + j];
                    dw_fc2[k * K_CLASSES + j] += out_fc1[n * FC1 + k] * g;
                    g_fc1[n * FC1 + k] += g * w_fc2[k * K_CLASSES + j];
                }
        for (size_t i = 0; i < g_fc1.size(); ++i)
            if (out_fc1[i] <= 0.0f) g_fc1[i] = 0.0f;

        // FC1 Backward
        std::fill(g_p2.begin(), g_p2.end(), 0.0f);
        std::fill(dw_fc1.begin(), dw_fc1.end(), 0.0f);
        for (int n = 0; n < B; ++n)
            for (int k = 0; k < F_IN; ++k)
                for (int j = 0; j < FC1; ++j)
                {
                    float g = g_fc1[n * FC1 + j];
                    dw_fc1[k * FC1 + j] += out_p2[n * F_IN + k] * g;
                    g_p2[n * F_IN + k] += g * w_fc1[k * FC1 + j];
                }

        // Pool2 & Conv2 Backward
        std::fill(g_c2.begin(), g_c2.end(), 0.0f);
        for (size_t i = 0; i < g_p2.size(); ++i)
            if (out_c2[idx_p2[i]] > 0.0f) g_c2[idx_p2[i]] += g_p2[i];
        conv_bwd(out_p1.data(), w_c2.data(), g_c2.data(), g_p1.data(), dw_c2.data(), db_c2.data(),
                 B, C1, 14, 14, C2);

        // Pool1 & Conv1 Backward
        std::fill(g_c1.begin(), g_c1.end(), 0.0f);
        for (size_t i = 0; i < g_p1.size(); ++i)
            if (out_c1[idx_p1[i]] > 0.0f) g_c1[idx_p1[i]] += g_p1[i];
        conv_bwd(x, w_c1.data(), g_c1.data(), g_c1.data(), dw_c1.data(), db_c1.data(),
                 B, 1, 28, 28, C1);
    }
    auto t_end = Clock::now();
    return elapsedMs(t_start, t_end) / static_cast<double>(num_batches_to_bench);
}

int main()
{
    try
    {
        fs::create_directories("results");

        // ====================================================================
        // 1. Load Full MNIST Dataset (Serial CPU I/O)
        // ====================================================================
        cnn::MNISTDataset train_ds, test_ds;
        auto t_load_0 = Clock::now();
        if (!cnn::MNISTLoader::loadDataset("data/train-images-idx3-ubyte",
                                           "data/train-labels-idx1-ubyte",
                                           train_ds))
        {
            std::cerr << "Failed to load MNIST training dataset.\n";
            return 1;
        }
        if (!cnn::MNISTLoader::loadDataset("data/t10k-images-idx3-ubyte",
                                           "data/t10k-labels-idx1-ubyte",
                                           test_ds))
        {
            std::cerr << "Failed to load MNIST test dataset.\n";
            return 1;
        }
        auto t_load_1 = Clock::now();
        double t_data_load_ms = elapsedMs(t_load_0, t_load_1);

        std::cout << "Loaded MNIST: Train = " << train_ds.num_images
                  << " images, Test = " << test_ds.num_images
                  << " images (" << std::fixed << std::setprecision(2)
                  << t_data_load_ms << " ms)\n";

        // ====================================================================
        // 2. Build CNN Architecture
        // ====================================================================
        const size_t batch_size = 64;
        const int epochs = 5;
        const float lr = 0.05f;

        cnn::Sequential model;
        model.add(std::make_shared<cnn::Conv2D>(1, 16, 3, 1, 1, 101), "Conv2D_1 (1->16, 3x3)");
        model.add(std::make_shared<cnn::ReLU>(), "ReLU_1");
        model.add(std::make_shared<cnn::MaxPool2D>(2, 2), "MaxPool2D_1 (2x2)");
        model.add(std::make_shared<cnn::Conv2D>(16, 32, 3, 1, 1, 202), "Conv2D_2 (16->32, 3x3)");
        model.add(std::make_shared<cnn::ReLU>(), "ReLU_2");
        model.add(std::make_shared<cnn::MaxPool2D>(2, 2), "MaxPool2D_2 (2x2)");
        model.add(std::make_shared<cnn::Flatten>(), "Flatten (32x7x7->1568)");
        model.add(std::make_shared<cnn::Linear>(32 * 7 * 7, 128, 303), "Linear_1 (1568->128)");
        model.add(std::make_shared<cnn::ReLU>(), "ReLU_3");
        model.add(std::make_shared<cnn::Linear>(128, 10, 404), "Linear_2 (128->10)");

        cnn::CrossEntropyLoss criterion;

        cnn::DataLoader train_loader(train_ds, batch_size, true, false, 42);
        cnn::DataLoader test_loader(test_ds, batch_size, false, false, 42);

        // ====================================================================
        // 3. GPU Training + Per-Layer Profiling
        // ====================================================================
        std::vector<double> fwd_layer_ms(model.size(), 0.0);
        std::vector<double> bwd_layer_ms(model.size(), 0.0);
        double total_dataloader_ms = 0.0;
        double total_loss_fwd_ms = 0.0;
        double total_loss_bwd_ms = 0.0;
        double total_train_acc_d2h_ms = 0.0;

        struct EpochSummary
        {
            int epoch;
            double avg_loss;
            double train_acc;
            double epoch_wall_ms;
        };
        std::vector<EpochSummary> epoch_summaries;

        std::vector<float> h_logits_buf;
        auto t_train_start = Clock::now();

        for (int epoch = 0; epoch < epochs; ++epoch)
        {
            auto t_ep_0 = Clock::now();
            train_loader.reset();

            double epoch_loss_sum = 0.0;
            size_t epoch_correct = 0;
            size_t epoch_samples = 0;
            size_t num_batches = 0;

            while (train_loader.hasNext())
            {
                auto t_dl_0 = Clock::now();
                cnn::Batch batch = train_loader.nextBatch();
                auto t_dl_1 = Clock::now();
                total_dataloader_ms += elapsedMs(t_dl_0, t_dl_1);

                // Forward (profiled per layer)
                cnn::Tensor logits = model.forwardProfiled(batch.images, fwd_layer_ms);

                // Loss Forward
                auto t_lf_0 = Clock::now();
                float loss = criterion.forward(logits, batch.labels);
                auto t_lf_1 = Clock::now();
                total_loss_fwd_ms += elapsedMs(t_lf_0, t_lf_1);

                // Train Accuracy (D2H + argmax)
                auto t_acc_0 = Clock::now();
                size_t cur_bs = batch.labels.size();
                h_logits_buf.resize(cur_bs * 10);
                logits.copyToHost(h_logits_buf.data(), h_logits_buf.size());
                for (size_t n = 0; n < cur_bs; ++n)
                {
                    int pred = 0;
                    float best = h_logits_buf[n * 10];
                    for (int c = 1; c < 10; ++c)
                    {
                        if (h_logits_buf[n * 10 + c] > best)
                        {
                            best = h_logits_buf[n * 10 + c];
                            pred = c;
                        }
                    }
                    if (pred == static_cast<int>(batch.labels[n])) ++epoch_correct;
                }
                auto t_acc_1 = Clock::now();
                total_train_acc_d2h_ms += elapsedMs(t_acc_0, t_acc_1);

                // Loss Backward
                auto t_lb_0 = Clock::now();
                cnn::Tensor grad = criterion.backward(batch.labels);
                CUDA_CHECK(cudaDeviceSynchronize());
                auto t_lb_1 = Clock::now();
                total_loss_bwd_ms += elapsedMs(t_lb_0, t_lb_1);

                // Model Backward (profiled per layer)
                model.backwardProfiled(grad, lr, bwd_layer_ms);

                epoch_loss_sum += static_cast<double>(loss);
                epoch_samples += cur_bs;
                ++num_batches;
            }

            auto t_ep_1 = Clock::now();
            double ep_ms = elapsedMs(t_ep_0, t_ep_1);
            double avg_loss = epoch_loss_sum / static_cast<double>(num_batches);
            double train_acc = 100.0 * static_cast<double>(epoch_correct) / static_cast<double>(epoch_samples);
            epoch_summaries.push_back({epoch + 1, avg_loss, train_acc, ep_ms});

            std::cout << "Epoch [" << (epoch + 1) << "/" << epochs << "] "
                      << "Loss: " << std::fixed << std::setprecision(4) << avg_loss
                      << " | Train Acc: " << std::setprecision(2) << train_acc << "%"
                      << " | Time: " << ep_ms << " ms\n";
        }
        auto t_train_end = Clock::now();
        double total_train_wall_ms = elapsedMs(t_train_start, t_train_end);

        // ====================================================================
        // 4. Full Test Set Evaluation (10,000 images)
        // ====================================================================
        auto t_test_0 = Clock::now();
        test_loader.reset();
        size_t test_correct = 0;
        size_t test_total = 0;
        double test_loss_sum = 0.0;
        size_t test_batches = 0;
        std::vector<size_t> class_correct(10, 0);
        std::vector<size_t> class_total(10, 0);

        while (test_loader.hasNext())
        {
            cnn::Batch batch = test_loader.nextBatch();
            cnn::Tensor logits = model.forward(batch.images);
            float loss = criterion.forward(logits, batch.labels);
            test_loss_sum += static_cast<double>(loss);
            ++test_batches;

            size_t cur_bs = batch.labels.size();
            h_logits_buf.resize(cur_bs * 10);
            logits.copyToHost(h_logits_buf.data(), h_logits_buf.size());

            for (size_t n = 0; n < cur_bs; ++n)
            {
                int pred = 0;
                float best = h_logits_buf[n * 10];
                for (int c = 1; c < 10; ++c)
                {
                    if (h_logits_buf[n * 10 + c] > best)
                    {
                        best = h_logits_buf[n * 10 + c];
                        pred = c;
                    }
                }
                int label = static_cast<int>(batch.labels[n]);
                ++class_total[label];
                ++test_total;
                if (pred == label)
                {
                    ++class_correct[label];
                    ++test_correct;
                }
            }
        }
        auto t_test_1 = Clock::now();
        double total_test_wall_ms = elapsedMs(t_test_0, t_test_1);
        double test_acc = 100.0 * static_cast<double>(test_correct) / static_cast<double>(test_total);
        double test_avg_loss = test_loss_sum / static_cast<double>(test_batches);

        std::cout << "\nTest Set Evaluation (" << test_total << " images): "
                  << "Loss = " << std::setprecision(4) << test_avg_loss
                  << " | Accuracy = " << std::setprecision(2) << test_acc << "%"
                  << " | Time = " << total_test_wall_ms << " ms\n";

        // ====================================================================
        // 5. CPU Sequential Baseline Benchmark (for Amdahl's Law)
        // ====================================================================
        const size_t cpu_bench_batches = 5; // 5 * 64 = 320 images
        std::cout << "\nRunning CPU sequential baseline (" << cpu_bench_batches
                  << " batches = " << cpu_bench_batches * batch_size << " images)...\n";
        double cpu_ms_per_batch = benchmarkCpuSequentialPerBatchMs(train_ds, batch_size, cpu_bench_batches);
        size_t total_train_batches = train_loader.numBatches() * static_cast<size_t>(epochs);
        double cpu_compute_total_est_ms = cpu_ms_per_batch * static_cast<double>(total_train_batches);

        // ====================================================================
        // 6. Write results/cnn_results.txt
        // ====================================================================
        {
            std::ofstream out("results/cnn_results.txt");
            out << "=================================================================\n";
            out << "         CNN FROM SCRATCH (PURE CUDA) - FULL MNIST RESULTS       \n";
            out << "=================================================================\n\n";
            out << "Dataset:\n";
            out << "  Train images : " << train_ds.num_images << " (28x28x1)\n";
            out << "  Test images  : " << test_ds.num_images << " (28x28x1)\n\n";
            out << "Architecture:\n";
            for (size_t i = 0; i < model.size(); ++i)
            {
                out << "  [" << i << "] " << model.layerNames()[i] << "\n";
            }
            out << "\nHyperparameters:\n";
            out << "  Epochs        : " << epochs << "\n";
            out << "  Batch size    : " << batch_size << "\n";
            out << "  Learning rate : " << lr << "\n";
            out << "  Optimizer     : SGD\n\n";
            out << "Training Progress:\n";
            for (const auto& es : epoch_summaries)
            {
                out << "  Epoch " << es.epoch
                    << " | Loss: " << std::fixed << std::setprecision(4) << es.avg_loss
                    << " | Train Acc: " << std::setprecision(2) << es.train_acc << "%"
                    << " | Time: " << es.epoch_wall_ms << " ms\n";
            }
            out << "\nFinal Test Evaluation (" << test_total << " images):\n";
            out << "  Test Loss     : " << std::setprecision(4) << test_avg_loss << "\n";
            out << "  Test Accuracy : " << std::setprecision(2) << test_acc << "% ("
                << test_correct << "/" << test_total << ")\n";
            out << "  Test Time     : " << total_test_wall_ms << " ms\n\n";
            out << "Per-Class Test Accuracy:\n";
            for (int c = 0; c < 10; ++c)
            {
                double acc = 100.0 * static_cast<double>(class_correct[c]) / static_cast<double>(class_total[c]);
                out << "  Digit " << c << ": " << std::setprecision(2) << acc << "% ("
                    << class_correct[c] << "/" << class_total[c] << ")\n";
            }
        }

        // ====================================================================
        // 7. Compute & Write results/amdahl_metrics.txt
        // ====================================================================
        double gpu_fwd_total_ms = std::accumulate(fwd_layer_ms.begin(), fwd_layer_ms.end(), 0.0);
        double gpu_bwd_total_ms = std::accumulate(bwd_layer_ms.begin(), bwd_layer_ms.end(), 0.0);
        double gpu_compute_total_ms = gpu_fwd_total_ms + gpu_bwd_total_ms + total_loss_fwd_ms + total_loss_bwd_ms;

        // Serial portion in the end-to-end training pipeline:
        // Data loading (disk I/O) + DataLoader CPU batching/H2D + Train Accuracy D2H/argmax + minor host overhead
        double gpu_pipeline_total_ms = t_data_load_ms + total_train_wall_ms;
        double serial_measured_ms = t_data_load_ms + total_dataloader_ms + total_train_acc_d2h_ms;
        double other_host_overhead_ms = std::max(0.0, gpu_pipeline_total_ms - serial_measured_ms - gpu_compute_total_ms);
        double total_serial_ms = serial_measured_ms + other_host_overhead_ms;

        // Amdahl's Law formulation based on CPU baseline vs GPU:
        // T_cpu_total = T_serial + T_cpu_compute_total_est
        // f = T_cpu_compute_total_est / T_cpu_total
        double t_cpu_total_est_ms = total_serial_ms + cpu_compute_total_est_ms;
        double parallel_fraction_f = cpu_compute_total_est_ms / t_cpu_total_est_ms;
        double serial_fraction_1_minus_f = 1.0 - parallel_fraction_f;
        double s_max = 1.0 / serial_fraction_1_minus_f;
        double s_actual = t_cpu_total_est_ms / gpu_pipeline_total_ms;
        double gpu_compute_speedup = cpu_compute_total_est_ms / gpu_compute_total_ms;

        // Solve S_actual = 1 / ((1 - f) + f / p_eff) => p_eff = f / (1/S_actual - (1 - f))
        double denom = (1.0 / s_actual) - serial_fraction_1_minus_f;
        double p_eff = (denom > 0.0) ? (parallel_fraction_f / denom) : 0.0;

        {
            std::ofstream out("results/amdahl_metrics.txt");
            out << "=================================================================\n";
            out << "        AMDAHL'S LAW & PERFORMANCE PROFILING METRICS (GPU)       \n";
            out << "=================================================================\n\n";

            out << "[1] PIPELINE TIMING SUMMARY (Full 60,000 Train Images x " << epochs << " Epochs)\n";
            out << std::fixed << std::setprecision(4);
            out << "  Total Train Batches             : " << total_train_batches << " (batch_size=" << batch_size << ")\n";
            out << "  T_data_load (CPU Disk I/O)      : " << t_data_load_ms << " ms\n";
            out << "  T_dataloader (CPU Prep + H2D)   : " << total_dataloader_ms << " ms\n";
            out << "  T_train_acc (D2H + CPU argmax)  : " << total_train_acc_d2h_ms << " ms\n";
            out << "  T_host_overhead (Loop/Sync)     : " << other_host_overhead_ms << " ms\n";
            out << "  T_serial_total (Non-GPU)        : " << total_serial_ms << " ms\n";
            out << "  T_gpu_compute_total             : " << gpu_compute_total_ms << " ms\n";
            out << "  T_gpu_pipeline_total            : " << gpu_pipeline_total_ms << " ms\n";
            out << "  T_test_eval (10,000 images)     : " << total_test_wall_ms << " ms\n\n";

            out << "[2] PER-LAYER GPU KERNEL BREAKDOWN (CUDA Events)\n";
            out << "  Layer Name                 | Forward (ms) | Backward (ms) | Total (ms)  | Share (%)\n";
            out << "  ---------------------------+--------------+---------------+-------------+----------\n";
            for (size_t i = 0; i < model.size(); ++i)
            {
                double tot = fwd_layer_ms[i] + bwd_layer_ms[i];
                double pct = 100.0 * tot / gpu_compute_total_ms;
                out << "  " << std::left << std::setw(26) << model.layerNames()[i]
                    << " | " << std::right << std::setw(12) << fwd_layer_ms[i]
                    << " | " << std::setw(13) << bwd_layer_ms[i]
                    << " | " << std::setw(11) << tot
                    << " | " << std::setw(8) << std::setprecision(2) << pct << "%\n"
                    << std::setprecision(4);
            }
            double ce_tot = total_loss_fwd_ms + total_loss_bwd_ms;
            out << "  " << std::left << std::setw(26) << "CrossEntropyLoss"
                << " | " << std::right << std::setw(12) << total_loss_fwd_ms
                << " | " << std::setw(13) << total_loss_bwd_ms
                << " | " << std::setw(11) << ce_tot
                << " | " << std::setw(8) << std::setprecision(2) << (100.0 * ce_tot / gpu_compute_total_ms) << "%\n\n"
                << std::setprecision(4);

            out << "[3] CPU SEQUENTIAL BASELINE vs GPU\n";
            out << "  CPU Measured (" << cpu_bench_batches << " batches)       : " << (cpu_ms_per_batch * cpu_bench_batches) << " ms\n";
            out << "  CPU Compute Time per Batch      : " << cpu_ms_per_batch << " ms/batch\n";
            out << "  GPU Compute Time per Batch      : " << (gpu_compute_total_ms / total_train_batches) << " ms/batch\n";
            out << "  CPU Compute Total (Extrapolated): " << cpu_compute_total_est_ms << " ms\n";
            out << "  CPU Total Pipeline (Estimated)  : " << t_cpu_total_est_ms << " ms\n";
            out << "  Pure Compute Speedup (CPU/GPU)  : " << gpu_compute_speedup << "x\n\n";

            out << "[4] AMDAHL'S LAW PARAMETERS\n";
            out << std::setprecision(6);
            out << "  Parallelizable Fraction (f / P) : " << parallel_fraction_f << " (" << std::setprecision(4) << (parallel_fraction_f * 100.0) << "%)\n";
            out << std::setprecision(6);
            out << "  Serial Fraction (1 - f)         : " << serial_fraction_1_minus_f << " (" << std::setprecision(4) << (serial_fraction_1_minus_f * 100.0) << "%)\n";
            out << "  Theoretical Max Speedup (S_max) : " << s_max << "x\n";
            out << "  Actual End-to-End Speedup       : " << s_actual << "x\n";
            out << "  Effective Parallelism (p_eff)   : " << p_eff << "\n\n";

            out << "[5] AMDAHL'S LAW CURVE DATA (CSV: p, theoretical_speedup, efficiency)\n";
            out << "p,theoretical_speedup,parallel_efficiency\n";
            const int p_vals[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
            for (int p : p_vals)
            {
                double s_p = 1.0 / (serial_fraction_1_minus_f + parallel_fraction_f / static_cast<double>(p));
                double eff = s_p / static_cast<double>(p);
                out << p << "," << std::setprecision(4) << s_p << "," << std::setprecision(6) << eff << "\n";
            }
            out << "inf," << std::setprecision(4) << s_max << ",0.000000\n";
        }

        std::cout << "\nSaved results to:\n"
                  << "  - results/cnn_results.txt\n"
                  << "  - results/amdahl_metrics.txt\n";

        return 0;
    }
    catch (const std::exception& ex)
    {
        std::cerr << "[FATAL ERROR] " << ex.what() << "\n";
        return 1;
    }
}
