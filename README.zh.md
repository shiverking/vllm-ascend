<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm-ascend/main/docs/source/logos/vllm-ascend-logo-text-dark.png">
    <img alt="vllm-ascend" src="https://raw.githubusercontent.com/vllm-project/vllm-ascend/main/docs/source/logos/vllm-ascend-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
vLLM Ascend Plugin
</h3>

<p align="center">
| <a href="https://www.hiascend.com/en/"><b>关于昇腾</b></a> | <a href="https://docs.vllm.ai/projects/ascend/en/latest/"><b>官方文档</b></a> | <a href="https://slack.vllm.ai"><b>#sig-ascend</b></a> | <a href="https://discuss.vllm.ai/c/hardware-support/vllm-ascend-support"><b>用户论坛</b></a> | <a href="https://tinyurl.com/vllm-ascend-meeting"><b>社区例会</b></a> |
</p>

<p align="center">
<a href="README.md"><b>English</b></a> | <a><b>中文</b></a>
</p>

---
*最新消息* 🔥

- [2026/07] 我们发布了新的正式版本 [v0.23.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.23.0)! 请按照[官方指南](https://docs.vllm.ai/projects/ascend/en/v0.23.0/)开始在 Ascend 上部署 vLLM Ascend Plugin。
- [2026/05] 我们发布了新的正式版本 [v0.18.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.18.0)! 请按照[官方指南](https://docs.vllm.ai/projects/ascend/en/v0.18.0/)开始在Ascend上部署vLLM Ascend Plugin。
- [2026/02] 我们发布了新的正式版本 [v0.13.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.13.0)! 请按照[官方指南](https://docs.vllm.ai/projects/ascend/en/v0.13.0/)开始在Ascend上部署vLLM Ascend Plugin。

<details>
<summary>更多内容</summary>

- [2025/12] 我们发布了新的正式版本 [v0.11.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.11.0)! 请按照[官方指南](https://docs.vllm.ai/projects/ascend/en/v0.11.0/)开始在Ascend上部署vLLM Ascend Plugin。
- [2025/09] 我们发布了新的正式版本 [v0.9.1](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.9.1)! 请按照[官方指南](https://docs.vllm.ai/projects/ascend/en/v0.9.1/tutorials/large_scale_ep.html)开始在Ascend上部署大型专家并行 (EP)。
- [2025/08] 我们与vLLM和腾讯合作举办了[vLLM北京Meetup](https://mp.weixin.qq.com/s/7n8OYNrCC_I9SJaybHA_-Q)，！请查阅[活动幻灯片](https://drive.google.com/drive/folders/1Pid6NSFLU43DZRi0EaTcPgXsAzDvbBqF)。
- [2025/06] [用户案例](https://docs.vllm.ai/projects/ascend/en/latest/community/user_stories/index.html)现已上线！展示了LLaMA-Factory/verl/TRL/GPUStack等用户案例，展示了vLLM Ascend如何帮助昇腾用户在模型微调、评估、强化学习 (RL) 以及部署等场景中提升体验。
- [2025/06] [贡献者](https://docs.vllm.ai/projects/ascend/en/latest/community/contributors.html)页面现已上线！所有的贡献都值得被记录，感谢所有的贡献者。
- [2025/05] 我们发布了首个正式版本 [v0.7.3](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.7.3)！我们与 vLLM 社区合作发布了一篇博客文章，分享了我们的实践：[Introducing vLLM Hardware Plugin, Best Practice from Ascend NPU](https://blog.vllm.ai/2025/05/12/hardware-plugin.html)。
- [2025/03] 我们和vLLM团队举办了[vLLM Beijing Meetup](https://mp.weixin.qq.com/s/CGDuMoB301Uytnrkc2oyjg)! 请查阅[活动幻灯片](https://drive.google.com/drive/folders/1Pid6NSFLU43DZRi0EaTcPgXsAzDvbBqF).
- [2025/02] vLLM社区正式创建了[vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend)仓库，让vLLM可以无缝运行在Ascend NPU。
- [2024/12] 我们正在与 vLLM 社区合作，以支持 [[RFC]: Hardware pluggable](https://github.com/vllm-project/vllm/issues/11162).

</details>

---

## 总览

vLLM 昇腾插件 (`vllm-ascend`) 是一个由社区维护的让vLLM在Ascend NPU无缝运行的后端插件。

此插件是 vLLM 社区中支持昇腾后端的推荐方式。它遵循[[RFC]: Hardware pluggable](https://github.com/vllm-project/vllm/issues/11162)所述原则：通过解耦的方式提供了vLLM对Ascend NPU的支持。

使用 vLLM 昇腾插件，可以让类Transformer、混合专家(MOE)、嵌入、多模态等流行的大语言模型在 Ascend NPU 上无缝运行。

支持的模型详细信息，请参考[模型支持列表](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/support_matrix/supported_models.html)。

## 准备

- 硬件：Atlas 800I A2 Inference系列、Atlas A2 Training系列、Atlas 800I A3 Inference系列、Atlas A3 Training系列、Atlas 300I Duo（实验性支持）
- 操作系统：Linux
- 软件：
    - Python >= 3.10, < 3.13
    - CANN == 9.1.0 (Ascend HDK 版本详见 [CANN 9.1.0 版本说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/softwareinst/releasenote/9.1.0/release-notes.md))
    - PyTorch == 2.10.0, TorchNPU == 2.10.0.post4
    - vLLM (与vllm-ascend版本一致)

## 开始使用

推荐您使用以下版本快速开始使用：

| Version    | Release type | Doc                                  |
|------------|--------------|--------------------------------------|
| v0.23.0 | 最新正式/稳定版本 | 请查看[快速开始](https://docs.vllm.ai/projects/ascend/en/v0.23.0/quick_start.html)和[安装指南](https://docs.vllm.ai/projects/ascend/en/v0.23.0/installation.html)了解更多 |

### Qwen3-ASR 音频 Encoder 图模式

请在对应 NPU 的 v0.23.0 环境中安装配套的 vLLM 和 vLLM-Ascend。
两个仓库使用同名分支 `qwen3-asr-audio-encoder-v023`。
以下命令在 310P 和 910B 上都开启 Audio Encoder Body 图，适用于 FP16、TP1。

```bash
VLLM_VERSION=0.23.0 vllm serve /models/Qwen3-ASR-1.7B \
  --host 127.0.0.1 --port 1025 \
  --served-model-name Qwen3-ASR-1.7B \
  --dtype float16 --tensor-parallel-size 1 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"audio_encoder_aclgraph_sizes":[26,104,208,416]}'
```

| 参数 | 用途 | 支持设备 |
| ---- | ---- | -------- |
| `audio_encoder_aclgraph_sizes` | 启动时捕获的 Body 图尺寸，单位是 CNN 后的有效 token 数。尺寸排序去重，`[]` 关闭音频图。 | 310P、910B |
| `audio_encoder_frontend_graph_batches` | 可选 CNN 前端图的 chunk 批大小。例如 `[1,2,4,8]`，最大档不能超过模型的 `conv_chunksize`。 | 910B |
| `audio_encoder_graph_gather` | 设为 `true` 时，把 CNN 输出的有效 token 提取放入 Body 图。 | 910B |

#### 推荐捕图配置

| 设备 | Body 图尺寸建议 | CNN 前端图和图内 gather |
| ---- | -------------- | ----------------------- |
| 310P | 从 `[26,104,208,416]` 起步。短音频较多且经常补到 104 时，优先试加 `52`。 | CNN 和有效 token 压紧在图外。 |
| 910B | 从 `[26,104,208,416]` 起步。需要覆盖更多中间长度时，可试用 `[26,52,78,104,156,208,312,416]`。 | 可选 CNN 批大小 `[1,2,4,8]`，并按需开启图内 gather。 |

Body 图尺寸应根据日志中的 `seq_lens`、`padding`、`replays` 和 `eager` 调整。推荐值用于起步和逐档压测。
两款设备均可配置超过 7 张 Body 图。实际能捕获的数量取决于 CANN event、显存和同时开启的其他图。
如果启动捕图遇到 event 或显存不足，减少图尺寸档位或先缩小最大尺寸，再逐项验证。

三个音频参数都放在同一个 `--additional-config` JSON 里。只跑 Body 图时，省略后两项。
910B 可用以下参数替换启动命令中的 `--additional-config`，试跑八档 Body 图和可选前端优化。

```bash
--additional-config '{
  "audio_encoder_aclgraph_sizes":[26,52,78,104,156,208,312,416],
  "audio_encoder_frontend_graph_batches":[1,2,4,8],
  "audio_encoder_graph_gather":true
}'
```

`FULL_DECODE_ONLY` 控制文本 Decode 图。音频图由尺寸列表开启。
旧的 `cudagraph_mm_encoder` 和 `encoder_cudagraph_token_budgets` 仍可用。
新旧尺寸同时指定时必须一致。如果旧配置给了尺寸，关闭音频图时请一并移除旧字段。
使用 `--enforce-eager` 时会跳过图模式。

310P 已支持压紧 CNN 输出：在 **图外**用布尔 mask 去掉无效帧，然后将紧凑的有效 token 送入 Body 图。
Body 图按完整 Attention 序列分块，将每块向上填充到可用图尺寸，并用设备侧 mask 隔离 dummy token。
超过最大图尺寸的单条 Attention 序列走 eager。310P 会忽略非空的 CNN 图和图内 gather 配置并发出提示。

两款设备的 Body 默认产出投影和 `ln_post` 特征。图池按音频拆分两路输出，转写接口消费投影。
使用旧版 Qwen3-ASR CTC Worker 扩展时，无需另加双输出 patch 或修改 RPC。
`audio_tower(...)` 仍返回投影，旧 RPC 在同一次调用中从 `audio_tower._ctc_hidden` 读取打包后的 `ln_post` 特征。
启动日志 `[AUDIO_ENCODER_CTC] legacy dual-output compatibility enabled` 表示兼容层已安装；是否实际重放仍看下方的 `graph_used`。

服务启动后可发送转写请求验证命中。

```bash
curl --fail-with-body http://127.0.0.1:1025/v1/audio/transcriptions \
  -F model=Qwen3-ASR-1.7B \
  -F file=@sample.wav
```

启动日志 `[AUDIO_ENCODER_GRAPH] captured sizes=...` 表示图已捕获。
请求日志 `graph_used=True` 表示至少重放了一张图，`graph_hit=True` 表示这次 Encoder 调用的全部 token 走图。
启用 CNN 图时另外查看 `[AUDIO_FRONTEND_GRAPH] captured batches=...` 和请求日志中的 `graphs`。

#### 部署副本的调度器兼容性

如果现有 `vllm-ascend-copy` 部署在首个请求报 `SchedulerOutput` 缺少 `fixed_prefix_copies`，
请更新**实际加载的部署副本**后重启服务。标准 v0.23.0 的调度器不提供该字段，
Worker 会在执行前给缺失字段补上空列表，并保留调度器提供的复制任务。
重启后发起一次真实转写验证。
验证音频图时使用 `--dtype float16`，当前 BF16 音频 Encoder 走 eager。

## 分支策略

vllm-ascend有主干分支和开发分支。

- **main**: 主干分支，与vLLM的主干分支对应，并通过昇腾CI持续进行质量看护。
- **releases/vX.Y.Z**: 开发分支，随vLLM部分新版本发布而创建，比如`releases/v0.13.0`是vllm-ascend针对vLLM `v0.13.0` 版本的开发分支。

下面是维护中的分支：

| 分支              | 状态         | 备注                  |
|------------------|--------------|----------------------|
| main             | Maintained   | 基于vLLM main分支和vLLM最新版本（v0.23.0）CI看护   |
| v0.7.1-dev       | Unmaintained | 不再维护 |
| v0.7.3-dev       | Unmaintained | 只允许Bug修复，不会再发布新版本 |
| v0.9.1-dev       | Unmaintained | 只允许Bug修复，不会再发布新版本 |
| v0.11.0-dev      | Unmaintained | 只允许Bug修复，不会再发布新版本 |
| releases/v0.13.0 | Maintained   | 基于vLLM v0.13.0版本CI看护 |
| releases/v0.18.0 | Maintained   | 基于vLLM v0.18.0版本CI看护 |
| releases/v0.20.2rc | Maintained | 基于vLLM v0.20.2版本CI看护 |
| rfc/feature-name | Maintained   | 为协作创建的[特性分支](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html#feature-branches) |
| releases/v0.23.0 | Maintained   | 基于vLLM v0.23.0版本CI看护 |

请参阅[版本策略](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html)了解更多详细信息。

## 贡献

请参考[CONTRIBUTING](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/contribution/index.html)文档了解更多关于开发环境搭建、功能测试以及 PR 提交规范的信息。

我们欢迎并重视任何形式的贡献与合作：

- 请通过[Issue](https://github.com/vllm-project/vllm-ascend/issues)来告知我们您遇到的任何Bug。
- 请通过[用户论坛](https://discuss.vllm.ai/c/hardware-support/vllm-ascend-support)来交流使用问题和寻求帮助。

## 社区例会

- vLLM Ascend 每周社区例会: <https://tinyurl.com/vllm-ascend-meeting>
- 每周三下午，15:00 - 16:00 (UTC+8, [查看您的时区](https://dateful.com/convert/gmt8?t=15))

## 许可证

Apache 许可证 2.0，如 [LICENSE](./LICENSE) 文件中所示。
