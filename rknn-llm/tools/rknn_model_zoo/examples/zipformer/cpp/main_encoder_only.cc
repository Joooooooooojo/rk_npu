// Copyright (c) 2024 by Rockchip Electronics Co., Ltd. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysinfo.h>
#include "zipformer.h"
#include "audio_utils.h"
#include <iostream>
#include <vector>
#include <string>
#include "process.h"
#include <iomanip>

static void print_mem_usage(const char* tag) {
    struct sysinfo info;
    sysinfo(&info);
    printf("[MEM] %s: freeram=%lu MB, totalram=%lu MB\n",
           tag,
           info.freeram * info.mem_unit / 1024 / 1024,
           info.totalram * info.mem_unit / 1024 / 1024);
}

int main(int argc, char **argv)
{
    print_mem_usage("main_start");

    if (argc != 3)
    {
        printf("%s <encoder_path> <audio_path>\n", argv[0]);
        return -1;
    }

    const char *encoder_path = argv[1];
    const char *audio_path = argv[2];

    int ret;
    TIMER timer;
    rknn_zipformer_context_t rknn_app_ctx;
    audio_buffer_t audio;
    memset(&rknn_app_ctx, 0, sizeof(rknn_zipformer_context_t));
    memset(&audio, 0, sizeof(audio_buffer_t));

    timer.tik();
    ret = read_audio(audio_path, &audio);
    if (ret != 0)
    {
        printf("read audio fail! ret=%d audio_path=%s\n", ret, audio_path);
        ret = -1;
        goto cleanup;
    }

    if (audio.num_channels == 2)
    {
        ret = convert_channels(&audio);
        if (ret != 0)
        {
            printf("convert channels fail! ret=%d\n", ret);
            ret = -1;
            goto cleanup;
        }
    }

    if (audio.sample_rate != SAMPLE_RATE)
    {
        ret = resample_audio(&audio, audio.sample_rate, SAMPLE_RATE);
        if (ret != 0)
        {
            printf("resample audio fail! ret=%d\n", ret);
            ret = -1;
            goto cleanup;
        }
    }
    timer.tok();
    timer.print_time("read_audio & convert_channels & resample_audio");
    print_mem_usage("after_audio_load");

    timer.tik();
    ret = init_zipformer_model(encoder_path, &rknn_app_ctx.encoder_context);
    if (ret != 0)
    {
        printf("init_zipformer_model fail! ret=%d encoder_path=%s\n", ret, encoder_path);
        ret = -1;
        goto cleanup;
    }
    build_input_output(&rknn_app_ctx.encoder_context);
    timer.tok();
    timer.print_time("init_zipformer_encoder_model");
    print_mem_usage("after_encoder_init");

    {
        knf::FbankOptions fbank_opts;
        fbank_opts.frame_opts.samp_freq = 16000;
        fbank_opts.mel_opts.num_bins = 80;
        fbank_opts.mel_opts.high_freq = -400;
        fbank_opts.frame_opts.dither = 0;
        fbank_opts.frame_opts.snip_edges = false;
        knf::OnlineFbank fbank(fbank_opts);

        int num_frames = 0;
        int num_processed_frames = 0;
        int offset = N_OFFSET;
        int segment = N_SEGMENT;
        fbank.AcceptWaveform(SAMPLE_RATE, audio.data, audio.num_frames);
        num_frames = fbank.NumFramesReady();

        printf("[INFO] Total frames: %d, segment: %d, offset: %d\n", num_frames, segment, offset);
        printf("[INFO] Expected chunks: %d\n", (num_frames + offset - 1) / offset);

        float *encoder_input = (float *)rknn_app_ctx.encoder_context.inputs[0].buf;

        timer.tik();
        int chunk_count = 0;
        while ((num_frames - num_processed_frames) > 0)
        {
            printf("[INFO] Chunk %d: processing frames %d-%d\n", chunk_count, num_processed_frames, num_processed_frames + segment);
            print_mem_usage("before_encoder_infer");

            ret = get_kbank_frames(&fbank, num_processed_frames, segment, encoder_input);
            if (ret < 0)
            {
                break;
            }

            ret = rknn_inputs_set(rknn_app_ctx.encoder_context.rknn_ctx, 
                                  rknn_app_ctx.encoder_context.io_num.n_input, 
                                  rknn_app_ctx.encoder_context.inputs);
            if (ret < 0)
            {
                printf("rknn_input_set fail! ret=%d\n", ret);
                ret = -1;
                goto cleanup;
            }

            ret = rknn_run(rknn_app_ctx.encoder_context.rknn_ctx, nullptr);
            if (ret < 0)
            {
                printf("rknn_run fail! ret=%d\n", ret);
                ret = -1;
                goto cleanup;
            }

            ret = rknn_outputs_get(rknn_app_ctx.encoder_context.rknn_ctx, 
                                   rknn_app_ctx.encoder_context.io_num.n_output, 
                                   rknn_app_ctx.encoder_context.outputs, NULL);
            if (ret < 0)
            {
                printf("rknn_outputs_get fail! ret=%d\n", ret);
                ret = -1;
                goto cleanup;
            }

            for (int i = 1; i < rknn_app_ctx.encoder_context.io_num.n_input; i++)
            {
                if (rknn_app_ctx.encoder_context.input_attrs[i].fmt == RKNN_TENSOR_NHWC)
                {
                    int N = rknn_app_ctx.encoder_context.input_attrs[i].dims[0];
                    int H = rknn_app_ctx.encoder_context.input_attrs[i].dims[1];
                    int W = rknn_app_ctx.encoder_context.input_attrs[i].dims[2];
                    int C = rknn_app_ctx.encoder_context.input_attrs[i].dims[3];
                    convert_nchw_to_nhwc((float *)rknn_app_ctx.encoder_context.outputs[i].buf, 
                                         (float *)rknn_app_ctx.encoder_context.inputs[i].buf, 
                                         N, C, H, W);
                }
                else
                {
                    memcpy(rknn_app_ctx.encoder_context.inputs[i].buf, 
                           rknn_app_ctx.encoder_context.outputs[i].buf, 
                           rknn_app_ctx.encoder_context.inputs[i].size);
                }
            }

            num_processed_frames += offset;
            chunk_count++;
            print_mem_usage("after_encoder_infer");
        }
        timer.tok();
        timer.print_time("encoder_inference");

        printf("[INFO] Encoder-only test completed successfully! Processed %d chunks.\n", chunk_count);
    }

cleanup:
    if (audio.data)
    {
        free(audio.data);
    }

    ret = release_zipformer_model(&rknn_app_ctx.encoder_context);
    if (ret != 0)
    {
        printf("release_zipformer_model encoder_context fail! ret=%d\n", ret);
    }

    return 0;
}