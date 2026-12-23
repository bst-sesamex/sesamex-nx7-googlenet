#include "bsnn_model_load.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr int kSize = 224;
constexpr int kChannels = 3;
constexpr int kClasses = 1000;
constexpr int kTopK = 5;
constexpr float kMean = 0.5f;
constexpr float kStd = 0.5f;

struct TopItem { int id; float logit; float probability; };

double now_ms() {
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

uint16_t f32_to_f16(float v) {
    _Float16 h = static_cast<_Float16>(v);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_to_f32(uint16_t bits) {
    _Float16 h;
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
}

bool write_bytes(const fs::path& path, const void* data, size_t size) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    return static_cast<bool>(out);
}

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

bool load_labels(const fs::path& path, std::vector<std::string>& labels) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        labels.push_back(line);
    }
    return labels.size() == kClasses;
}

bool preprocess(const cv::Mat& source, std::vector<uint16_t>& input, cv::Mat& crop) {
    if (source.empty() || source.channels() != 3) return false;
    int side = std::min(source.cols, source.rows);
    int x = (source.cols - side) / 2;
    int y = (source.rows - side) / 2;
    crop = source(cv::Rect(x, y, side, side)).clone();
    cv::Mat resized;
    cv::resize(crop, resized, cv::Size(kSize, kSize), 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);
    input.resize(kChannels * kSize * kSize);
    for (int c = 0; c < kChannels; ++c) {
        for (int row = 0; row < kSize; ++row) {
            for (int col = 0; col < kSize; ++col) {
                float pixel = static_cast<float>(resized.at<cv::Vec3b>(row, col)[c]) / 255.0f;
                float normalized = (pixel - kMean) / kStd;
                input[c * kSize * kSize + row * kSize + col] = f32_to_f16(normalized);
            }
        }
    }
    return true;
}

std::vector<TopItem> topk(const uint16_t* output) {
    std::vector<TopItem> values;
    values.reserve(kClasses);
    float max_value = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < kClasses; ++i) {
        float v = f16_to_f32(output[i]);
        values.push_back({i, v, 0.0f});
        max_value = std::max(max_value, v);
    }
    double sum = 0.0;
    for (auto& item : values) {
        item.probability = static_cast<float>(std::exp(static_cast<double>(item.logit - max_value)));
        sum += item.probability;
    }
    for (auto& item : values) item.probability = static_cast<float>(item.probability / sum);
    std::partial_sort(values.begin(), values.begin() + kTopK, values.end(),
                      [](const TopItem& a, const TopItem& b) {
                          return a.probability > b.probability;
                      });
    values.resize(kTopK);
    return values;
}

bool write_topk(const fs::path& path, const std::vector<TopItem>& items,
                const std::vector<std::string>& labels) {
    std::ofstream out(path);
    if (!out) return false;
    out << "[\n";
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        out << "  {\"rank\":" << (i + 1)
            << ",\"class_id\":" << item.id
            << ",\"label\":\"" << json_escape(labels[item.id]) << "\""
            << ",\"logit\":" << std::setprecision(9) << item.logit
            << ",\"probability\":" << item.probability
            << ",\"probability_percent\":" << item.probability * 100.0f << "}";
        if (i + 1 != items.size()) out << ",";
        out << "\n";
    }
    out << "]\n";
    return static_cast<bool>(out);
}

bool write_panel(const cv::Mat& source, const std::vector<TopItem>& items,
                 const std::vector<std::string>& labels, const fs::path& path) {
    const int width = 1400, height = 760;
    cv::Mat panel(height, width, CV_8UC3, cv::Scalar(248, 248, 248));
    const int image_x = 30, image_y = 70, image_w = 600, image_h = 620;
    double scale = std::min(static_cast<double>(image_w) / source.cols,
                            static_cast<double>(image_h) / source.rows);
    cv::Mat shown;
    cv::resize(source, shown, cv::Size(std::max(1, static_cast<int>(source.cols * scale)),
                                      std::max(1, static_cast<int>(source.rows * scale))),
               0, 0, cv::INTER_AREA);
    shown.copyTo(panel(cv::Rect(image_x + (image_w - shown.cols) / 2,
                                image_y + (image_h - shown.rows) / 2,
                                shown.cols, shown.rows)));
    cv::putText(panel, "Original input", cv::Point(image_x, 42),
                cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(30, 30, 30), 2, cv::LINE_AA);
    cv::putText(panel, "GoogLeNet ImageNet Top-5", cv::Point(700, 42),
                cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(30, 30, 30), 2, cv::LINE_AA);
    const int chart_x = 700, chart_y = 130, chart_w = 620, bar_h = 62, gap = 52;
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        int y = chart_y + static_cast<int>(i) * (bar_h + gap);
        int bar_w = std::max(1, static_cast<int>(item.probability * chart_w));
        cv::rectangle(panel, cv::Rect(chart_x, y, chart_w, bar_h), cv::Scalar(225, 225, 225), -1);
        cv::rectangle(panel, cv::Rect(chart_x, y, std::min(bar_w, chart_w), bar_h),
                      cv::Scalar(190, 105, 35), -1);
        std::ostringstream label;
        label << (i + 1) << ". class_id=" << item.id << " " << labels[item.id];
        cv::putText(panel, label.str(), cv::Point(chart_x, y - 10),
                    cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(30, 30, 30), 2, cv::LINE_AA);
        std::ostringstream percent;
        percent << std::fixed << std::setprecision(2) << item.probability * 100.0f << "%";
        cv::putText(panel, percent.str(), cv::Point(chart_x + 10, y + 40),
                    cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(20, 20, 20), 2, cv::LINE_AA);
    }
    return cv::imwrite(path.string(), panel);
}

void usage(const char* name) {
    std::fprintf(stderr,
        "Usage: %s --model metadata.bin --image input.jpg --labels labels.txt "
        "--output new_dir [--topk 5]\n", name);
}

int main(int argc, char** argv) {
    std::string metadata, image_path, labels_path, output_path;
    int topk_value = kTopK;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&](std::string& value) -> bool {
            if (i + 1 >= argc) return false;
            value = argv[++i];
            return true;
        };
        if (arg == "--model") { if (!next(metadata)) return 2; }
        else if (arg == "--image") { if (!next(image_path)) return 2; }
        else if (arg == "--labels") { if (!next(labels_path)) return 2; }
        else if (arg == "--output") { if (!next(output_path)) return 2; }
        else if (arg == "--topk") { std::string v; if (!next(v)) return 2; topk_value = std::stoi(v); }
        else { usage(argv[0]); return 2; }
    }
    if (metadata.empty() || image_path.empty() || labels_path.empty() || output_path.empty() || topk_value != 5) {
        usage(argv[0]); return 2;
    }
    fs::path out(output_path);
    std::error_code fs_error;
    if (!out.parent_path().empty() && !fs::exists(out.parent_path())) {
        if (!fs::create_directories(out.parent_path(), fs_error) || fs_error) {
            std::fprintf(stderr, "cannot create output parent directory: %s (%s)\n",
                         out.parent_path().c_str(), fs_error.message().c_str());
            return 2;
        }
    }
    if (!fs::create_directory(out, fs_error)) {
        std::fprintf(stderr, "output directory must be new: %s (%s)\n",
                     output_path.c_str(), fs_error.message().c_str());
        return 2;
    }
    std::vector<std::string> labels;
    if (!load_labels(labels_path, labels)) {
        std::fprintf(stderr, "labels file must contain 1000 lines\n"); return 1;
    }
    double frame_start = now_ms();
    double stage = now_ms();
    cv::Mat source = cv::imread(image_path, cv::IMREAD_COLOR);
    double read_ms = now_ms() - stage;
    if (source.empty()) { std::fprintf(stderr, "cannot read image\n"); return 1; }
    stage = now_ms();
    std::vector<uint16_t> input;
    cv::Mat crop;
    if (!preprocess(source, input, crop)) { std::fprintf(stderr, "preprocess failed\n"); return 1; }
    double preprocess_ms = now_ms() - stage;
    if (!write_bytes(out / "input_fp16.bin", input.data(), input.size() * sizeof(uint16_t)) ||
        !cv::imwrite((out / "input_original.jpg").string(), source) ||
        !cv::imwrite((out / "input_crop.jpg").string(), crop)) return 1;

    stage = now_ms();
    BSNN_MODEL model(metadata, 1);
    if (!model.model_init_succ_) { std::fprintf(stderr, "BSNN model init failed\n"); return 1; }
    double model_init_ms = now_ms() - stage;
    stage = now_ms();
    if (!model.Run(reinterpret_cast<uint8_t*>(input.data()), input.size() * sizeof(uint16_t))) {
        std::fprintf(stderr, "BSNN inference failed\n"); return 1;
    }
    double inference_ms = now_ms() - stage;
    const auto& attrs = model.GetOutputAttrs();
    const auto& outputs = model.GetOutputs();
    if (attrs.size() != 1 || !outputs[0] || !outputs[0]->va || attrs[0].size < kClasses * sizeof(uint16_t)) {
        std::fprintf(stderr, "unexpected output contract\n"); return 1;
    }
    const auto* output = static_cast<const uint16_t*>(outputs[0]->va);
    if (!write_bytes(out / "output_logits_fp16.bin", output, kClasses * sizeof(uint16_t))) return 1;
    auto items = topk(output);
    if (!write_topk(out / "top5.json", items, labels)) return 1;
    if (!write_panel(source, items, labels, out / "result_panel.jpg")) return 1;
    double save_ms = now_ms() - stage;
    double frame_total_ms = now_ms() - frame_start;
    std::ofstream timing(out / "timing.json");
    timing << "{\n"
           << "  \"read_ms\": " << read_ms << ",\n"
           << "  \"preprocess_ms\": " << preprocess_ms << ",\n"
           << "  \"model_init_ms\": " << model_init_ms << ",\n"
           << "  \"inference_ms\": " << inference_ms << ",\n"
           << "  \"bsnn_run_wait_ms\": " << model.GetLastInferMs() << ",\n"
           << "  \"visualization_and_save_ms\": " << save_ms << ",\n"
           << "  \"frame_total_ms\": " << frame_total_ms << ",\n"
           << "  \"input_shape\": [1,3,224,224],\n"
           << "  \"output_shape\": [1,1000],\n"
           << "  \"input_dtype\": \"float16\",\n"
           << "  \"output_dtype\": \"float16\"\n}\n";
    std::cout << "-> bsnn model inference time : " << model.GetLastInferMs() << " ms\n";
    std::cout << "-> Inference FPS: " << (1000.0 / model.GetLastInferMs()) << "\n";
    std::cout << "saved result directory: " << output_path << "\n";
    return 0;
}
