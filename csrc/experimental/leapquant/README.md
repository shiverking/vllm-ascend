# Ascend AIV LeapQuant 核心实现

通过 `leapquant_config` 为接入 Ascend GDN 路径的 BF16 混合注意力模型启用。启用条件由模型的
GDN 头数、实际缓存规格和原生库的布局能力决定。GDN 的 key/value 头维度均需为 128，
两种头数都需能被 TP 整除，且 value-to-key 分组比例为整数。要求 PP/PCP/DCP=1，并关闭
MTP、权重量化、全注意力 KV 量化和缓存传输。使用前缀缓存时，Mamba 缓存采用 `align` 模式。

每个 rank 的 SSM 块大小为本地 value 头数乘以 32768 字节。注意力块的 token 数由 SSM 块大小
除以 K 缓存每 token 的字节数计算，结果需为 128 的整数倍。共享缓存的块步长必须相同，
因此若显式指定 `--block-size`，取计算出的值。此目录需要单独编译，新版库会报告支持的头布局。

保留 W=16、R=4：GDN 状态由 INT8 残差、FP32 缩放、FP16 低秩因子和更新记录组成。
每 16 个 decode token 折叠一次；保留 FP16 溢出保护、FP32 回退、安全 Newton 除法、
FP32 取整及 UB 工作区隔离。包格式为 LQ04，内容 27744 字节，每头 serving 步长 32768。
权重及全注意力缓存保持原精度。预填充仍使用原有 GDN 计算，只在导入/导出状态时压缩。

## Qwen3.5-9B TP1 启动示例

```bash
cmake -S csrc/experimental/leapquant -B /path/to/leapquant-build \
  -DSOC_VERSION=Ascend910B3 \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.1.0
cmake --build /path/to/leapquant-build -j8
```

两个仓库切到配套的 `cloud-drive-core` 分支后，可按实际安装路径调整以下命令：

```bash
export PYTHONPATH=/path/to/vllm-core:/path/to/vllm-ascend-core:$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=7
vllm serve /home/models/Qwen3.5-9B \
  --served-model-name Qwen3.5-9B --host 0.0.0.0 --port 1025 \
  --tensor-parallel-size 1 --max-model-len 16384 \
  --max-num-seqs 512 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.99 --enable-prefix-caching --enable-chunked-prefill \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32,64,96,128,160,176,192,208,224,256,272,288,296,304,320,336,352,368,384,416,448,480,512]}' \
  --additional-config '{"fixed_prefix_cache":{"budget_fraction":0.02},"leapquant_config":{"enabled":true,"library":"/path/to/leapquant-build/lib/libleapquant_native.so","cores":40},"data_movement_optimizations":{"prefill_state_layout":true,"batched_prefix_copy":true,"greedy_no_fp32_cast":true}}'
```

CANN 环境、驱动和插件自定义算子包需要按其正常安装说明配置。
删除 `leapquant_config` 可关闭状态压缩。删除 `fixed_prefix_cache` 可关闭固定前缀接口。
三项搬运优化默认关闭，可分别启用：小批 prefill 状态布局融合、设备端批量前缀复制、
满足条件的 greedy 采样跳过 FP32 转换；不满足适用条件时回退原实现。

## Qwen3.8-27B TP4 启动示例

每个 TP rank 有 4 个 Q/K 头和 12 个 V 头，三个 V 头共享一组 Q/K。
每层每个 rank 的 GDN 状态使用 384 KiB，原始 FP32 状态使用 768 KiB。
注意力缓存块为 768 个 token。
每个 rank 在一轮 AIV 调度内能完成的最多 3 个预填充请求使用融合状态布局转换。
TP4 运行时保持 `data_movement_optimizations` 的默认值。门控张量尾部按有效字节数读取。

下面的例子在 `Ascend910_9362` 上使用物理芯片 0、1、4、5。
其他机器请将 `SOC_VERSION` 和可见设备列表替换为实际值。

```bash
cmake -S csrc/experimental/leapquant -B /path/to/leapquant-build \
  -DSOC_VERSION=Ascend910_9362 \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.1.0
cmake --build /path/to/leapquant-build -j8

export ASCEND_RT_VISIBLE_DEVICES=0,1,4,5
vllm serve /cache/qwen3.8-27B \
  --tensor-parallel-size 4 --dtype bfloat16 \
  --served-model-name Qwen3.8-27B --max-model-len 4096 --enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16]}' \
  --additional-config '{"leapquant_config":{"enabled":true,"library":"/path/to/leapquant-build/lib/libleapquant_native.so"}}'
```

可用 `benchmarks/ops/bench_leapquant.py` 验证各 rank 的状态导入与恢复、
跨折叠边界的误差和解码延迟。`--model-config` 指向模型的 `config.json`。
例如 Qwen3.8-27B 的 TP2 每 rank 有 8 个 key 头和 24 个 value 头，块大小为 768。
TP8 每 rank 有 2 个 key 头和 6 个 value 头，块大小为 384。

## 固定前缀缓存

使用原生调度策略，无自定义吞吐调度、老化、队列扫描或 admission 参数。
固定前缀路径仅保留非对齐检查点和跳过文本计算后的视觉内存预算保护。
移除调度后不能直接引用旧实验的吞吐值作为本分支性能承诺。

固定前缀接口：`POST /v1/fixed-prefixes` 注册一个普通单图聊天请求并预热，
`GET /v1/fixed-prefixes/{prefix_id}` 查状态，`DELETE` 释放无活跃请求的前缀。
`POST /v1/fixed-prefix/completions` 传 `prefix_id`、`image_url` 和可选采样参数。
服务重启后必须重新注册。前缀块受到预算限制并被固定，后续可写尾块及 GDN 状态私有复制。

客户端见 [Direct Guided](../../../examples/online_serving/direct_guided/README.md)。
