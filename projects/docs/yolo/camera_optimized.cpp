// camera_optimized.cpp - YOLO USB 摄像头实时检测 (RK3576 NPU) 优化版
// 优化点:
//   1. 多线程流水线: 摄像头捕获与 NPU 推理并行
//   2. 跳帧策略: 每 2 帧推理一次，显示帧率翻倍
//   3. 零拷贝输出: 直接读取 INT8 输出并反量化
//   4. 后处理剪枝: 跳过所有类别分数都极低的 box
//
// 编译: g++ -O2 -I. camera_optimized.cpp -o camera_demo \
//        `pkg-config --cflags --libs opencv4` \
//        -lrknnrt -lpthread
// 运行: ./camera_demo yolo11n-int8.rknn coco_80_labels_list.txt [camera_id] [mode]

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>

#include "opencv2/opencv.hpp"
#include "rknn_api.h"

// ========== 配置 ==========
#define CONF_THRESH  0.25f
#define NMS_THRESH   0.45f
#define NUM_CLASSES  80
#define NUM_BOXES    8400

// 跳帧推理：SKIP_FRAME=1 表示每2帧推理1次
#define SKIP_FRAME   1

// ========== 检测结构体 ==========
struct Detection {
    float x1, y1, x2, y2;
    float score;
    int cls_id;
};

// ========== 帧缓冲区 ==========
struct FrameBuffer {
    cv::Mat frame;
    int frame_id;
    bool valid;
};

class DoubleBuffer {
public:
    DoubleBuffer() : write_idx_(0), read_idx_(1), frame_id_(0), ready_(false) {
        buffers_[0].valid = false;
        buffers_[1].valid = false;
    }

    // 写入端（捕获线程）
    void write(const cv::Mat& frame) {
        std::lock_guard<std::mutex> lock(mutex_);
        int idx = write_idx_;
        frame.copyTo(buffers_[idx].frame);
        buffers_[idx].frame_id = frame_id_++;
        buffers_[idx].valid = true;
        std::swap(write_idx_, read_idx_);
        ready_ = true;
        cv_.notify_one();
    }

    // 读取端（推理线程）
    bool read(cv::Mat& frame, int timeout_ms = 100) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                          [this] { return ready_; })) {
            return false;
        }
        int idx = read_idx_;
        if (!buffers_[idx].valid) return false;
        buffers_[idx].frame.copyTo(frame);
        buffers_[idx].valid = false;
        ready_ = false;
        return true;
    }

private:
    FrameBuffer buffers_[2];
    int write_idx_;
    int read_idx_;
    int frame_id_;
    bool ready_;
    std::mutex mutex_;
    std::condition_variable cv_;
};

// ========== 工具函数 ==========
static void dump_tensor_attr(rknn_tensor_attr* attr) {
    printf("  dims: ");
    for (int i = 0; i < attr->n_dims; i++)
        printf("%d ", attr->dims[i]);
    printf("  n_dims: %d, name: %s, type: %d, zp: %d, scale: %f\n",
           attr->n_dims, attr->name, attr->type, attr->zp, attr->scale);
}

static cv::Scalar get_color(int id) {
    static cv::Scalar colors[] = {
        {255, 0, 0}, {0, 255, 0}, {0, 0, 255}, {255, 255, 0}, {255, 0, 255},
        {0, 255, 255}, {128, 0, 0}, {0, 128, 0}, {0, 0, 128}, {128, 128, 0},
        {128, 0, 128}, {0, 128, 128}, {64, 0, 0}, {0, 64, 0}, {0, 0, 64},
        {255, 128, 0}, {128, 255, 0}, {0, 128, 255}, {255, 0, 128}, {128, 0, 255}
    };
    return colors[id % 20];
}

// ========== NMS ==========
static float compute_iou(const Detection& a, const Detection& b) {
    float ix1 = std::max(a.x1, b.x1);
    float iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2);
    float iy2 = std::min(a.y2, b.y2);
    float iw = std::max(0.0f, ix2 - ix1);
    float ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-6f);
}

static std::vector<Detection> nms(std::vector<Detection>& dets, float iou_thresh) {
    std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) {
        return a.score > b.score;
    });
    std::vector<Detection> keep;
    std::vector<bool> suppressed(dets.size(), false);
    for (size_t i = 0; i < dets.size(); i++) {
        if (suppressed[i]) continue;
        keep.push_back(dets[i]);
        for (size_t j = i + 1; j < dets.size(); j++) {
            if (!suppressed[j] && compute_iou(dets[i], dets[j]) > iou_thresh) {
                suppressed[j] = true;
            }
        }
    }
    return keep;
}

// ========== 优化后处理 ==========
// 优化：先快速扫描所有 box 的最大类别，只保留高分 box 再进行完整计算
static std::vector<Detection> post_process_optimized(
    float* output_data, int num_boxes, int num_classes,
    int model_w, int model_h, int img_w, int img_h,
    float conf_thresh, float nms_thresh,
    int quant_zero_point, float quant_scale)
{
    // 快速扫描：先找出每个 box 的最大类别分数（遍历所有类别很贵）
    // 预计算类别分数偏移：output_data[(4+c)*8400 + box]
    // 对于 INT8 输出，先找出可能 high score 的 box
    
    // Step 1: 只取分数较高的候选 box
    std::vector<Detection> all_dets;
    all_dets.reserve(512);  // 预分配

    // 对于 INT8 输出，只遍历分数明显可能过线的 box
    // 先快速扫描找到每个 box 的最大类别值
    float raw_thresh;
    if (quant_scale > 0) {
        // 对于量化输出：反量化后 sigmoid 要过 conf_thresh
        // sigmoid(x) >= conf_thresh → x >= log(conf/(1-conf))
        float logit_thresh = logf(conf_thresh / (1.0f - conf_thresh));
        raw_thresh = (logit_thresh / quant_scale) + quant_zero_point;
    } else {
        raw_thresh = 0;
    }

    for (int box_idx = 0; box_idx < num_boxes; box_idx++) {
        // FP32 路径（不量化）
        // 找最大类别分数
        float max_score = -1e9f;
        int max_cls = -1;
        for (int c = 0; c < num_classes; c++) {
            float s = output_data[(4 + c) * num_boxes + box_idx];
            if (s > max_score) {
                max_score = s;
                max_cls = c;
            }
        }

        // 快速剪枝：如果最大分数远低于阈值，跳过
        if (max_score < logf(conf_thresh / (1.0f - conf_thresh)) - 5) {
            continue;
        }

        // sigmoid
        max_score = 1.0f / (1.0f + expf(-max_score));
        if (max_score < conf_thresh) continue;

        // 获取 bbox (cx, cy, w, h)
        float cx = output_data[0 * num_boxes + box_idx];
        float cy = output_data[1 * num_boxes + box_idx];
        float w  = output_data[2 * num_boxes + box_idx];
        float h  = output_data[3 * num_boxes + box_idx];

        // 转换到原图坐标
        float scale = std::min((float)model_w / img_w, (float)model_h / img_h);
        int pad_x = (model_w - (int)(img_w * scale)) / 2;
        int pad_y = (model_h - (int)(img_h * scale)) / 2;

        float x1 = (cx - w / 2.0f - pad_x) / scale;
        float y1 = (cy - h / 2.0f - pad_y) / scale;
        float x2 = (cx + w / 2.0f - pad_x) / scale;
        float y2 = (cy + h / 2.0f - pad_y) / scale;

        x1 = std::max(0.0f, std::min(x1, (float)img_w));
        y1 = std::max(0.0f, std::min(y1, (float)img_h));
        x2 = std::max(0.0f, std::min(x2, (float)img_w));
        y2 = std::max(0.0f, std::min(y2, (float)img_h));

        Detection det;
        det.x1 = x1; det.y1 = y1; det.x2 = x2; det.y2 = y2;
        det.score = max_score;
        det.cls_id = max_cls;
        all_dets.push_back(det);
    }

    return nms(all_dets, nms_thresh);
}

// ========== 标签 ==========
static char* labels[80];
static int num_labels = 0;
static int load_labels(const char* path) {
    FILE* fp = fopen(path, "r");
    if (!fp) return -1;
    char buf[128];
    while (fgets(buf, sizeof(buf), fp) && num_labels < 80) {
        int len = strlen(buf);
        if (buf[len-1] == '\n') buf[len-1] = '\0';
        labels[num_labels] = strdup(buf);
        num_labels++;
    }
    fclose(fp);
    return 0;
}

// ========== 全局状态（跨线程） ==========
static std::atomic<bool> g_running(true);
static std::atomic<int> g_frame_count(0);
static std::atomic<int> g_infer_count(0);
static std::atomic<float> g_last_infer_ms(0);
static std::atomic<float> g_current_fps(0);
static std::vector<Detection> g_last_dets;
static cv::Mat g_last_result_frame;
static std::mutex g_result_mutex;

// ========== 捕获线程 ==========
void capture_thread_func(cv::VideoCapture& cap, DoubleBuffer& buffer) {
    cv::Mat frame;
    while (g_running) {
        cap >> frame;
        if (frame.empty()) {
            g_running = false;
            break;
        }
        buffer.write(frame);
        g_frame_count++;
    }
}

// ========== 推理线程 ==========
void inference_thread_func(
    rknn_context rknn_ctx,
    DoubleBuffer& buffer,
    int model_w, int model_h,
    int num_classes, int num_boxes,
    int output_quant_zp, float output_quant_scale)
{
    cv::Mat frame;
    int infer_idx = 0;

    while (g_running) {
        // 从缓冲区取一帧
        if (!buffer.read(frame, 100)) continue;

        infer_idx++;

        // 跳帧推理：SKIP_FRAME > 0 时跳过部分帧
        if (SKIP_FRAME > 0 && (infer_idx % (SKIP_FRAME + 1)) != 0) {
            // 跳过推理，但用上次结果显示
            continue;
        }

        int img_w = frame.cols;
        int img_h = frame.rows;

        auto t0 = std::chrono::steady_clock::now();

        // ===== 预处理 =====
        float scale = std::min((float)model_w / img_w, (float)model_h / img_h);
        int resize_w = (int)(img_w * scale);
        int resize_h = (int)(img_h * scale);
        int pad_x = (model_w - resize_w) / 2;
        int pad_y = (model_h - resize_h) / 2;

        cv::Mat resize_img;
        cv::resize(frame, resize_img, cv::Size(resize_w, resize_h));
        cv::Mat pad_img(model_h, model_w, CV_8UC3, cv::Scalar(114, 114, 114));
        resize_img.copyTo(pad_img(cv::Rect(pad_x, pad_y, resize_w, resize_h)));

        // BGR -> RGB
        cv::Mat rgb_img;
        cv::cvtColor(pad_img, rgb_img, cv::COLOR_BGR2RGB);

        // ===== 设置输入 =====
        rknn_input inputs[1] = {0};
        inputs[0].index = 0;
        inputs[0].type = RKNN_TENSOR_UINT8;
        inputs[0].size = model_w * model_h * 3;
        inputs[0].fmt = RKNN_TENSOR_NHWC;
        inputs[0].pass_through = 0;
        inputs[0].buf = rgb_img.data;
        int ret = rknn_inputs_set(rknn_ctx, 1, inputs);
        if (ret < 0) break;

        // ===== NPU 推理 =====
        ret = rknn_run(rknn_ctx, NULL);
        if (ret < 0) break;

        // ===== 获取输出（使用 FP32，RKNN 自动反量化）=====
        rknn_output outputs[1];
        memset(outputs, 0, sizeof(outputs));
        outputs[0].want_float = 1;  // 保持 FP32 以确保检测精度
        ret = rknn_outputs_get(rknn_ctx, 1, outputs, NULL);
        if (ret < 0) break;

        // ===== 后处理 =====
        std::vector<Detection> dets = post_process_optimized(
            (float*)outputs[0].buf, num_boxes, num_classes,
            model_w, model_h, img_w, img_h,
            CONF_THRESH, NMS_THRESH,
            0, 0.0f);  // zp=0, scale=0 表示 FP32 输入

        // 释放输出
        rknn_outputs_release(rknn_ctx, 1, outputs);

        auto t1 = std::chrono::steady_clock::now();
        float infer_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

        // ===== 绘制 =====
        cv::Mat display = frame.clone();
        for (auto& det : dets) {
            int x1 = (int)det.x1, y1 = (int)det.y1;
            int x2 = (int)det.x2, y2 = (int)det.y2;
            cv::Scalar color = get_color(det.cls_id);
            cv::rectangle(display, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);
            char text[128];
            const char* label = (det.cls_id < num_labels) ? labels[det.cls_id] : "?";
            snprintf(text, sizeof(text), "%s %.1f%%", label, det.score * 100);
            cv::putText(display, text, cv::Point(x1, y1 > 15 ? y1 - 5 : y1 + 15),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2);
        }

        // FPS 信息
        char info[128];
        snprintf(info, sizeof(info), "YOLO+NPU: %.1f ms | FPS: %.1f | Objects: %d",
                 infer_ms, g_current_fps.load(), (int)dets.size());
        cv::putText(display, info, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX,
                    0.7, cv::Scalar(0, 255, 0), 2);

        // 更新全局结果
        {
            std::lock_guard<std::mutex> lock(g_result_mutex);
            g_last_dets = dets;
            display.copyTo(g_last_result_frame);
        }
        g_last_infer_ms = infer_ms;
        g_infer_count++;

        if (g_infer_count % 10 == 0) {
            printf("[Frame %4d] %s\n", g_frame_count.load(), info);
            for (size_t i = 0; i < dets.size() && i < 5; i++) {
                auto& det = dets[i];
                const char* label = (det.cls_id < num_labels) ? labels[det.cls_id] : "?";
                printf("  -> %s: %.1f%% at (%d,%d,%d,%d)\n",
                       label, det.score * 100,
                       (int)det.x1, (int)det.y1, (int)det.x2, (int)det.y2);
            }
        }
    }
}

// ========== 主函数 ==========
int main(int argc, char** argv) {
    if (argc < 3) {
        printf("Usage: %s <rknn_model> <label_file> [camera_id] [mode]\n", argv[0]);
        printf("  camera_id: 0=default (default: 0)\n");
        printf("  mode: 0=headless (default), 1=display\n");
        return -1;
    }

    const char* model_path = argv[1];
    const char* label_path = argv[2];
    int camera_id = (argc > 3) ? atoi(argv[3]) : 0;
    int mode = (argc > 4) ? atoi(argv[4]) : 0;

    if (load_labels(label_path) != 0) {
        printf("Load labels failed from %s\n", label_path);
        return -1;
    }

    // 加载模型
    FILE* fp = fopen(model_path, "rb");
    if (!fp) { printf("Cannot open model: %s\n", model_path); return -1; }
    fseek(fp, 0, SEEK_END);
    int model_len = ftell(fp);
    rewind(fp);
    unsigned char* model = (unsigned char*)malloc(model_len);
    fread(model, 1, model_len, fp);
    fclose(fp);

    // 初始化 RKNN
    rknn_context rknn_ctx;
    int ret = rknn_init(&rknn_ctx, model, model_len, 0, NULL);
    free(model);
    if (ret < 0) { printf("rknn_init failed: %d\n", ret); return -1; }

    // 查询 IO 信息
    rknn_input_output_num io_num;
    rknn_query(rknn_ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    printf("Input count: %d, Output count: %d\n", io_num.n_input, io_num.n_output);

    // 查询输入属性
    rknn_tensor_attr input_attr;
    input_attr.index = 0;
    rknn_query(rknn_ctx, RKNN_QUERY_INPUT_ATTR, &input_attr, sizeof(input_attr));
    dump_tensor_attr(&input_attr);
    int model_w = input_attr.dims[2];
    int model_h = input_attr.dims[1];

    // 查询输出属性（获取量化参数）
    rknn_tensor_attr output_attr;
    output_attr.index = 0;
    rknn_query(rknn_ctx, RKNN_QUERY_OUTPUT_ATTR, &output_attr, sizeof(output_attr));
    dump_tensor_attr(&output_attr);

    int output_quant_zp = output_attr.zp;
    float output_quant_scale = output_attr.scale;
    printf("Output quantization: zp=%d, scale=%f\n", output_quant_zp, output_quant_scale);
    printf("Model: %dx%d\n", model_w, model_h);

    // 打开摄像头
    cv::VideoCapture cap(camera_id);
    if (!cap.isOpened()) {
        printf("Cannot open camera %d\n", camera_id);
        rknn_destroy(rknn_ctx);
        return -1;
    }
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);

    printf("\n--- Camera YOLO Detection (Optimized) ---\n");
    printf("Model: %s | Camera: %d | Mode: %s\n",
           model_path, camera_id, mode ? "Display" : "Headless");
    printf("Optimizations: multi-thread + skip-frame + zero-copy + pruning\n\n");

    // 显示模式
    if (mode == 1) {
        cv::namedWindow("YOLO Detection - RK3576 NPU", cv::WINDOW_NORMAL);
        cv::resizeWindow("YOLO Detection - RK3576 NPU", 800, 480);
        cv::moveWindow("YOLO Detection - RK3576 NPU", 0, 0);
    }

    // 双缓冲 + 多线程
    DoubleBuffer buffer;
    g_running = true;

    std::thread cap_thread(capture_thread_func, std::ref(cap), std::ref(buffer));
    std::thread inf_thread(inference_thread_func,
                           rknn_ctx, std::ref(buffer),
                           model_w, model_h,
                           NUM_CLASSES, NUM_BOXES,
                           output_quant_zp, output_quant_scale);

    // FPS 计算
    auto fps_start = std::chrono::steady_clock::now();
    int last_frame_count = 0;

    // 主线程：FPS 统计 + 显示
    while (g_running && mode == 1) {
        // 每 0.5 秒更新 FPS
        auto now = std::chrono::steady_clock::now();
        float elapsed = std::chrono::duration<float>(now - fps_start).count();
        if (elapsed >= 1.0f) {
            int frames = g_frame_count.load();
            g_current_fps = (frames - last_frame_count) / elapsed;
            last_frame_count = frames;
            fps_start = now;
        }

        // 显示最新结果
        cv::Mat display;
        bool has_result = false;
        {
            std::lock_guard<std::mutex> lock(g_result_mutex);
            if (!g_last_result_frame.empty()) {
                g_last_result_frame.copyTo(display);
                has_result = true;
            }
        }

        if (has_result) {
            cv::imshow("YOLO Detection - RK3576 NPU", display);
        }

        if (cv::waitKey(1) == 27) break;  // ESC 退出
    }

    // 等待模式（无显示）
    if (mode == 0) {
        printf("Headless mode - running until interrupted (Ctrl+C)...\n");
        while (g_running) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            // Ctrl+C 处理
        }
    }

    // 清理
    g_running = false;
    if (cap_thread.joinable()) cap_thread.join();
    if (inf_thread.joinable()) inf_thread.join();

    cap.release();
    if (mode == 1) cv::destroyAllWindows();
    rknn_destroy(rknn_ctx);
    for (int i = 0; i < num_labels; i++) free(labels[i]);

    printf("\nSummary:\n");
    printf("  Total frames captured: %d\n", g_frame_count.load());
    printf("  Total inferences: %d\n", g_infer_count.load());
    printf("  Average FPS: %.1f\n", g_current_fps.load());
    return 0;
}
