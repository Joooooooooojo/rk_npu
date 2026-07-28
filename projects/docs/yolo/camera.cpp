// camera.cpp - YOLO USB 摄像头实时检测 (RK3576 NPU)
// 适配 Ultralytics 导出的单输出模型 (1x84x8400)
// 编译: g++ -O2 camera.cpp -o camera_demo \
//       -I. `pkg-config --cflags --libs opencv4` \
//       -lrknnrt -lpthread
// 运行: ./camera_demo yolo11n.rknn coco_80_labels_list.txt [camera_id] [mode]

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cmath>

#include "opencv2/opencv.hpp"
#include "rknn_api.h"

// ---------- 检测结构体 ----------
struct Detection {
    float x1, y1, x2, y2;  // 原图坐标
    float score;
    int cls_id;
};

// ---------- 打印张量信息 ----------
static void dump_tensor_attr(rknn_tensor_attr* attr) {
    printf("  dims: ");
    for (int i = 0; i < attr->n_dims; i++)
        printf("%d ", attr->dims[i]);
    printf("  n_dims: %d, name: %s, type: %d, zp: %d, scale: %f\n",
           attr->n_dims, attr->name, attr->type, attr->zp, attr->scale);
}

// ---------- 颜色调色板 ----------
static cv::Scalar get_color(int id) {
    static cv::Scalar colors[] = {
        {255, 0, 0}, {0, 255, 0}, {0, 0, 255}, {255, 255, 0}, {255, 0, 255},
        {0, 255, 255}, {128, 0, 0}, {0, 128, 0}, {0, 0, 128}, {128, 128, 0},
        {128, 0, 128}, {0, 128, 128}, {64, 0, 0}, {0, 64, 0}, {0, 0, 64},
        {255, 128, 0}, {128, 255, 0}, {0, 128, 255}, {255, 0, 128}, {128, 0, 255}
    };
    return colors[id % 20];
}

// ---------- NMS ----------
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

// ---------- 后处理: Ultralytics 单输出 1x84x8400 ----------
// 输出格式: [1, 84, 8400] (FP16)
//   84 = 4 (cx, cy, w, h) + 80 (类别分数)
//   8400 = 检测框数量
static std::vector<Detection> post_process_single_output(
    float* output_data, int num_boxes, int num_classes,
    int model_w, int model_h, int img_w, int img_h,
    float conf_thresh, float nms_thresh)
{
    // output_data 布局: [1, 84, 8400] 即 output_data[cls*8400 + box_idx]
    // 前 4 行是 cx, cy, w, h，后 80 行是各类别分数

    std::vector<Detection> all_dets;

    for (int box_idx = 0; box_idx < num_boxes; box_idx++) {
        // 找最大类别分数 (不做 sigmoid，因为 sigmoid 是单调函数)
        float max_score = -1e9f;
        int max_cls = -1;
        for (int c = 0; c < num_classes; c++) {
            float s = output_data[(4 + c) * num_boxes + box_idx];
            if (s > max_score) {
                max_score = s;
                max_cls = c;
            }
        }

        // 对 raw logit 做 sigmoid 再比较阈值
        max_score = 1.0f / (1.0f + expf(-max_score));
        if (max_score < conf_thresh) continue;

        // 获取 bbox (cx, cy, w, h) - 相对于模型输入尺寸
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

        // clamp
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

    // NMS
    return nms(all_dets, nms_thresh);
}

// ---------- COCO 标签加载 ----------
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
    printf("Loaded %d labels\n", num_labels);
    return 0;
}

// ---------- 主函数 ----------
int main(int argc, char** argv) {
    if (argc < 3) {
        printf("Usage: %s <rknn_model> <label_file> [camera_id] [mode]\n", argv[0]);
        printf("  camera_id: 0=default USB camera (default: 0)\n");
        printf("  mode: 0=headless+save (default), 1=display\n");
        return -1;
    }
    const char* model_path = argv[1];
    const char* label_path = argv[2];
    int camera_id = (argc > 3) ? atoi(argv[3]) : 0;
    int mode = (argc > 4) ? atoi(argv[4]) : 0;

    // 加载标签
    if (load_labels(label_path) != 0) {
        printf("Load labels failed from %s\n", label_path);
        return -1;
    }

    // 读取模型文件
    FILE* fp = fopen(model_path, "rb");
    if (!fp) { printf("Cannot open model: %s\n", model_path); return -1; }
    fseek(fp, 0, SEEK_END);
    int model_len = ftell(fp);
    rewind(fp);
    unsigned char* model = (unsigned char*)malloc(model_len);
    if (fread(model, 1, model_len, fp) != (size_t)model_len) {
        printf("Read model failed\n"); free(model); fclose(fp); return -1;
    }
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
    bool is_fp16 = (input_attr.type == RKNN_TENSOR_FLOAT16);
    printf("Model precision: %s (input auto-converted from UINT8)\n", is_fp16 ? "FP16" : "INT8");

    // 查询输出属性
    rknn_tensor_attr output_attr;
    output_attr.index = 0;
    rknn_query(rknn_ctx, RKNN_QUERY_OUTPUT_ATTR, &output_attr, sizeof(output_attr));
    dump_tensor_attr(&output_attr);

    printf("Model: %dx%d, outputs: %d\n", model_w, model_h, io_num.n_output);

    // 打开摄像头
    cv::VideoCapture cap(camera_id);
    if (!cap.isOpened()) {
        printf("Cannot open camera %d\n", camera_id);
        rknn_destroy(rknn_ctx);
        return -1;
    }
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);

    printf("\n--- Camera YOLO Detection Started ---\n");
    printf("Model: %s | Camera: %d | Mode: %s\n\n",
           model_path, camera_id, mode ? "Display" : "Headless (save)");

    // 显示模式：预先创建窗口
    if (mode == 1) {
        cv::namedWindow("YOLO Detection - RK3576 NPU", cv::WINDOW_NORMAL);
        cv::resizeWindow("YOLO Detection - RK3576 NPU", 800, 480);
        cv::moveWindow("YOLO Detection - RK3576 NPU", 0, 0);
    }

    int frame_count = 0;
    int save_interval = 30;
    auto fps_start = std::chrono::steady_clock::now();

    while (true) {
        cv::Mat frame;
        cap >> frame;
        if (frame.empty()) break;
        frame_count++;

        int img_w = frame.cols;
        int img_h = frame.rows;

        auto t0 = std::chrono::steady_clock::now();

        // LetterBox resize
        float scale = std::min((float)model_w / img_w, (float)model_h / img_h);
        int resize_w = (int)(img_w * scale);
        int resize_h = (int)(img_h * scale);
        int pad_x = (model_w - resize_w) / 2;
        int pad_y = (model_h - resize_h) / 2;

        cv::Mat resize_img;
        cv::resize(frame, resize_img, cv::Size(resize_w, resize_h));
        cv::Mat pad_img(model_h, model_w, CV_8UC3, cv::Scalar(114, 114, 114));
        resize_img.copyTo(pad_img(cv::Rect(pad_x, pad_y, resize_w, resize_h)));

        auto t_preprocess = std::chrono::steady_clock::now();

        // BGR -> RGB (Ultralytics 模型输入是 RGB)
        cv::Mat rgb_img;
        cv::cvtColor(pad_img, rgb_img, cv::COLOR_BGR2RGB);

        // 设置输入（始终使用 UINT8，RKNN 自动转换到模型精度）
        rknn_input inputs[1] = {0};
        inputs[0].index = 0;
        inputs[0].type = RKNN_TENSOR_UINT8;
        inputs[0].size = model_w * model_h * 3;
        inputs[0].fmt = RKNN_TENSOR_NHWC;
        inputs[0].pass_through = 0;  // 让 RKNN 自动处理精度转换
        inputs[0].buf = rgb_img.data;
        ret = rknn_inputs_set(rknn_ctx, 1, inputs);
        if (ret < 0) { printf("rknn_inputs_set failed: %d\n", ret); break; }

        auto t_input_set = std::chrono::steady_clock::now();

        // 推理
        ret = rknn_run(rknn_ctx, NULL);
        if (ret < 0) { printf("rknn_run failed: %d\n", ret); break; }

        auto t_npu_run = std::chrono::steady_clock::now();

        // 获取输出 (FP32)
        rknn_output outputs[1];
        memset(outputs, 0, sizeof(outputs));
        outputs[0].want_float = 1;  // 请求 FP32 输出
        ret = rknn_outputs_get(rknn_ctx, io_num.n_output, outputs, NULL);
        if (ret < 0) { printf("rknn_outputs_get failed: %d\n", ret); break; }

        auto t_output_get = std::chrono::steady_clock::now();

        // 后处理: 解析 1x84x8400
        float* output_data = (float*)outputs[0].buf;
        int num_boxes = 8400;
        int num_classes = 80;

        // 调试：第一帧打印输出范围
        static bool debug_printed = false;
        if (!debug_printed) {
            float min_val = 1e9f, max_val = -1e9f;
            float max_cls_score = -1e9f;
            int max_cls_idx = -1;
            for (int i = 0; i < 84 * num_boxes; i++) {
                if (output_data[i] < min_val) min_val = output_data[i];
                if (output_data[i] > max_val) max_val = output_data[i];
            }
            for (int c = 0; c < num_classes; c++) {
                for (int b = 0; b < num_boxes; b++) {
                    float s = output_data[(4 + c) * num_boxes + b];
                    if (s > max_cls_score) { max_cls_score = s; max_cls_idx = c; }
                }
            }
            printf("[DEBUG] Output range: [%.4f, %.4f], max class score: %.4f (cls %d)\n",
                   min_val, max_val, max_cls_score, max_cls_idx);
            // 打印前10个box的最大类别分数分布
            int above_05 = 0, above_025 = 0, above_01 = 0;
            for (int b = 0; b < num_boxes; b++) {
                float ms = -1e9f;
                for (int c = 0; c < num_classes; c++) {
                    float s = output_data[(4 + c) * num_boxes + b];
                    if (s > ms) ms = s;
                }
                if (ms > 0.5f) above_05++;
                if (ms > 0.25f) above_025++;
                if (ms > 0.1f) above_01++;
            }
            printf("[DEBUG] Boxes with score>0.5: %d, >0.25: %d, >0.1: %d\n",
                   above_05, above_025, above_01);
            debug_printed = true;
        }

        auto t_postprocess_start = std::chrono::steady_clock::now();

        std::vector<Detection> dets = post_process_single_output(
            output_data, num_boxes, num_classes,
            model_w, model_h, img_w, img_h,
            0.25f, 0.45f);

        auto t_postprocess_end = std::chrono::steady_clock::now();

        // 释放输出
        rknn_outputs_release(rknn_ctx, io_num.n_output, outputs);

        auto t1 = std::chrono::steady_clock::now();
        float infer_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

        // 详细性能分析（每10帧输出一次）
        if (frame_count % 10 == 0) {
            float preprocess_ms = std::chrono::duration<float, std::milli>(t_preprocess - t0).count();
            float input_set_ms = std::chrono::duration<float, std::milli>(t_input_set - t_preprocess).count();
            float npu_run_ms = std::chrono::duration<float, std::milli>(t_npu_run - t_input_set).count();
            float output_get_ms = std::chrono::duration<float, std::milli>(t_output_get - t_npu_run).count();
            float postprocess_ms = std::chrono::duration<float, std::milli>(t_postprocess_end - t_postprocess_start).count();
            printf("[PERF] preprocess:%.1fms input:%.1fms NPU:%.1fms output:%.1fms postprocess:%.1fms total:%.1fms\n",
                   preprocess_ms, input_set_ms, npu_run_ms, output_get_ms, postprocess_ms, infer_ms);
        }

        // 绘制检测框
        for (auto& det : dets) {
            int x1 = (int)det.x1, y1 = (int)det.y1;
            int x2 = (int)det.x2, y2 = (int)det.y2;
            cv::Scalar color = get_color(det.cls_id);

            cv::rectangle(frame, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);
            char text[128];
            const char* label = (det.cls_id < num_labels) ? labels[det.cls_id] : "?";
            snprintf(text, sizeof(text), "%s %.1f%%", label, det.score * 100);
            cv::putText(frame, text, cv::Point(x1, y1 > 15 ? y1 - 5 : y1 + 15),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2);
        }

        // 计算帧率
        auto fps_now = std::chrono::steady_clock::now();
        float fps = frame_count / std::chrono::duration<float>(fps_now - fps_start).count();
        char info[128];
        snprintf(info, sizeof(info), "YOLO+NPU: %.1f ms | FPS: %.1f | Objects: %d",
                 infer_ms, fps, (int)dets.size());
        cv::putText(frame, info, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX,
                    0.7, cv::Scalar(0, 255, 0), 2);

        // 终端输出
        if (frame_count % 10 == 0) {
            printf("[Frame %4d] %s\n", frame_count, info);
            for (size_t i = 0; i < dets.size() && i < 5; i++) {
                auto& det = dets[i];
                const char* label = (det.cls_id < num_labels) ? labels[det.cls_id] : "?";
                printf("  -> %s: %.1f%% at (%d,%d,%d,%d)\n",
                       label, det.score * 100,
                       (int)det.x1, (int)det.y1, (int)det.x2, (int)det.y2);
            }
        }

        // 保存结果（仅当检测到目标且画面有变化时）
        static cv::Mat prev_frame;
        static int screenshot_count = 0;
        static const int MAX_SCREENSHOTS = 100;
        static const std::string SCREENSHOT_DIR = "screenshots";
        static bool dir_created = false;

        // 创建截图目录
        if (!dir_created) {
            system("mkdir -p screenshots");
            dir_created = true;
        }

        // 检测画面变化（与上一帧比较）
        bool frame_changed = false;
        if (!prev_frame.empty()) {
            cv::Mat diff;
            cv::absdiff(prev_frame, frame, diff);
            cv::Scalar mean_diff = cv::mean(diff);
            // 如果平均像素差异 > 5，认为画面有变化
            frame_changed = (mean_diff[0] + mean_diff[1] + mean_diff[2]) / 3.0 > 5.0;
        }

        // 保存条件：检测到目标 或 画面有变化
        if ((dets.size() > 0 || frame_changed) && frame_count % 10 == 0) {
            // 超过限制时删除最老的
            if (screenshot_count >= MAX_SCREENSHOTS) {
                char oldest[128];
                int oldest_idx = (screenshot_count - MAX_SCREENSHOTS + 1) % MAX_SCREENSHOTS;
                snprintf(oldest, sizeof(oldest), "screenshots/detect_%04d.jpg", oldest_idx);
                remove(oldest);
            }

            char out_name[128];
            int file_idx = screenshot_count % MAX_SCREENSHOTS;
            snprintf(out_name, sizeof(out_name), "screenshots/detect_%04d.jpg", file_idx);
            cv::imwrite(out_name, frame);
            printf("  => Saved %s (objects: %d, changed: %s)\n", 
                   out_name, (int)dets.size(), frame_changed ? "yes" : "no");
            screenshot_count++;
        }

        // 保存当前帧用于下次比较
        frame.copyTo(prev_frame);

        // 显示
        if (mode == 1) {
            cv::imshow("YOLO Detection - RK3576 NPU", frame);
            if (cv::waitKey(1) == 27) break;
        }
    }

    cap.release();
    if (mode == 1) cv::destroyAllWindows();
    rknn_destroy(rknn_ctx);
    for (int i = 0; i < num_labels; i++) free(labels[i]);
    printf("Camera detection stopped. Total frames: %d\n", frame_count);
    return 0;
}
