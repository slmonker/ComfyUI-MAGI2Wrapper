# ComfyUI-MAGI2Wrapper · Dual Prefetch

**An experimental fork of [mesmerlord/ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper)** for [Sand AI MAGI-2](https://huggingface.co/sand-ai/MAGI-2). Based on [upstream 4ce06d8](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/commit/4ce06d8a6962b66ae15bd92aca74572e2e00354a). This fork adds a second sampler so you can compare two expert-loading strategies in one ComfyUI installation.

[English](#english) · [中文说明](#中文说明) · [T2V](dual_workflows/T2V.json) · [I2V](dual_workflows/I2V.json) · [Changes from upstream](https://github.com/slmonker/ComfyUI-MAGI2Wrapper/compare/4ce06d8a6962b66ae15bd92aca74572e2e00354a...main) · [Upstream guide](UPSTREAM.md)

> **License** — The [MAGI Model Community License](LICENSE) applies, including the use and training restrictions in Sections III and V.2, redistribution terms in Section IV and the Acceptable Use Policy in Annex 1. Commercial use requires separate written permission from Sand AI. See [NOTICE](NOTICE) and [third-party licenses](THIRD_PARTY_LICENSES.md). Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

## English

### What changed?

Upstream already prefetches weights. The added node changes how many expert batches can be prepared concurrently. It targets workloads where the GPU waits for CPU reads or copies. The original sampler remains available.

| Behavior | Upstream MAGI-2 Sampler | Added MAGI-2 Dual Prefetch Sampler |
|---|---|---|
| ComfyUI class | `MAGI2Sampler` | `MAGI2DualPrefetchSampler` |
| Expert batch staging | One producer with one queued batch. Upstream can also parallelize copies within a batch. | Two preparation workers with up to two pending batches, consumed in routing order. |
| Host memory | Reuses a pair of pinned buffers and supports direct reads on supported platforms. | Pins CPU slices separately for each batch. Bypasses the shared slab and direct-read path. |
| GPU transfers | One CUDA copy stream | One CUDA copy stream with a readiness event per batch |
| Fallback | Synchronous reads with prefetch off | Same fallback. No worker pool for banks already resident on the GPU. |
| Step log | `MAGI-2 step` | `MAGI-2 [DualPrefetch] step` when selected with CUDA prefetch enabled |

Both nodes use the same model, quantization, routing, noise schedule, memory planner and decoder. Existing workflows keep their selected sampler. Two workers can increase pinned RAM and temporary VRAM use. Fast storage, a warm cache or contention can favor the original sampler. No speedup is guaranteed.

### Install and run

1. Keep only **one** wrapper active. Move any existing upstream wrapper and legacy `Magi2DualPrefetch` add-on outside `custom_nodes` before installing this fork. Keep your model files.
2. Run these commands from the ComfyUI directory with the Python environment that runs ComfyUI. Check the Transformers version in [requirements.txt](requirements.txt) first.

```bash
git clone https://github.com/slmonker/ComfyUI-MAGI2Wrapper.git custom_nodes/ComfyUI-MAGI2Wrapper
python -m pip install -r custom_nodes/ComfyUI-MAGI2Wrapper/requirements.txt
```

3. Follow the [model layout](UPSTREAM.md#model-files). [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) needs about 245 GB for the transformer alone. Restart ComfyUI. Drag in [T2V](dual_workflows/T2V.json) or [I2V](dual_workflows/I2V.json). For I2V, load a photo and match the first-frame dimensions to the sampler. [API graphs](dual_workflows) end in `_api.json`.
4. For an existing workflow, replace only the sampler. Connect `model`, `text`, optional `first_frame` and `samples`. Enable `prefetch` on Block Swap. The examples use native audio/video output. RTX interpolation is optional and external.

### Starting settings

For a first run use the included **automatic** templates. Start at 848 × 480, 5 seconds, 12.5 fps, 16 steps, `fast_grouped_mm=true`, `prefetch=true`, `keep_cache=false`. Use `tile_size=256` for decoding. The following Block Swap values are limits. The planner can reduce them for longer clips or less free memory.

| Scenario | experts_per_batch | token_chunk | ram_cache_gb | vram_cache_gb |
|---|---:|---:|---:|---:|
| Auto, main branch | 0 | 0 | -1 | -1 |
| Conservative first test on a 32 GiB GPU with 128 GiB RAM, 5–10 s | 32 | 1024 | 32 | 10 |
| Same hardware, 15 s | 32 | 1024 | 32 | 6 |
| Troubleshooting memory pressure | 8 | 256 | 0 | 0 |

Cache limits are in GiB. Zero disables that cache. For a GPU allocation failure, reduce the VRAM cache first. For high system memory use, reduce RAM cache and disable prefetch if necessary. To compare, keep the checkpoint, prompt, seed and settings fixed, change only the sampler and time several warm steps plus the entire clip. Choose the original sampler to revert to upstream prefetch.

### Measurements and scope

These are **earlier standalone runs** on an RTX 5090 D, 32 GiB VRAM and 128 GiB RAM with INT4 ConvRot, 16 steps and 12.5 fps. Wall times include external RTX 2× interpolation and saving, excluding queue time. Different prompts were used. These are reference runs, not an A/B test of this port.

| Target | Resolution | Experts / chunk | RAM / VRAM cache (GiB) | End to end |
|---|---|---|---|---|
| 5 s | 848 × 480 | 64 / 2048 | 48 / 16 | 35m 15s |
| 10 s | 480 × 848 | 32 / 1024 | 32 / 10 | 40m 15s |
| 15 s | 848 × 480 | 32 / 1024 | 32 / 6 | 1h 11m 58s |

An earlier 10 s attempt with 64 / 2048 and 48 / 12 GiB stopped after step 4. The cause remains unknown. The current port was checked with ComfyUI node loading, canvas/API pairs, CUDA transfer tests and four real INT4 expert batches. A full render with this port is still unverified.

**Code changes** — [Node registration](nodes.py), [reader and queue](backend/dual_prefetch.py), [per-sampler option](backend/weights.py), [reader selection](backend/stream.py), [timing labels](backend/sampler.py), [examples](dual_workflows), [reader tests](tests/test_dual_prefetch.py) and [node tests](tests/test_dual_node.py). The [original standalone add-on](https://github.com/slmonker/ComfyUI-MAGI2Wrapper/tree/standalone-c6e1456/standalone/Magi2DualPrefetch) targets c6e1456 only.

## 中文说明

本仓库是 [mesmerlord/ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) 的非官方 Fork，主分支基于 [4ce06d8](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/commit/4ce06d8a6962b66ae15bd92aca74572e2e00354a)。原作者提供了单卡分批加载、量化支持、内存规划、音视频生成与解码。本分支增加可单独选择的双线程预取采样器，方便在同一套工作流里切换测试。

### 与原项目的区别

| 对比项 | 上游原采样器 | 本分支新增采样器 |
|---|---|---|
| 搜索名称 | MAGI-2 Sampler | MAGI-2 Dual Prefetch Sampler |
| 专家权重预取 | 单个工作线程负责准备下一批，批内还可并行复制 | 两个工作线程，最多两批待处理，按模型请求的顺序交付 |
| 主机内存 | 循环复用两块锁页缓冲区，在支持的平台上可直接读取文件 | 各批次单独锁定 CPU 张量切片，跳过原有共享缓冲区和直接读取路径 |
| 显卡传输 | 一条 CUDA 复制流 | 仍用一条复制流，逐批等待就绪事件 |
| 关闭预取 | 同步读取 | 沿用同步读取。权重已全部驻显存时跳过工作线程池 |
| 采样日志 | `MAGI-2 step` | 在 CUDA 上打开预取后显示 `MAGI-2 [DualPrefetch] step` |

模型权重、量化方式、专家路由、采样时间表、内存规划和解码方式保持一致。原工作流仍然调用原采样器。双线程适合尝试缓解 GPU 等待数据的问题，也可能增加锁页内存和临时显存开销。磁盘、缓存及并发负载都会影响结果，原版也可能更快。

### 安装与使用

1. 只保留一套同名节点。安装前将原 Wrapper 和旧版独立插件 `Magi2DualPrefetch` 移到 `custom_nodes` 目录以外备份。已有权重可继续使用。
2. 在 ComfyUI 根目录执行上方英文安装段的两条命令。务必使用 ComfyUI 实际运行的 Python，先检查 [依赖版本](requirements.txt)。Windows 便携版在 ComfyUI 根目录可用 `..\python_embeded\python.exe` 替换命令中的 `python`。
3. 按 [上游模型目录说明](UPSTREAM.md#model-files) 放置权重。仅 INT4 ConvRot 主模型就需要约 245 GB 磁盘空间。重启后拖入 [文生视频](dual_workflows/T2V.json) 或 [图生视频](dual_workflows/I2V.json) 工作流。图生视频请自行上传首帧，首帧编码尺寸与采样尺寸要一致。带 `_api.json` 后缀的文件用于接口调用。
4. 已有工作流只需换采样器，接回 `model`、`text`、可选的 `first_frame` 和输出 `samples`。在 Block Swap 中开启 `prefetch`。示例直接保存带音频的视频，RTX 补帧需另接外部插件。

### 参数建议

初次使用先跑示例的自动配置。建议 848 × 480、5 秒、12.5 fps、16 步，开启 `prefetch` 和 `fast_grouped_mm`，关闭 `keep_cache`，解码 `tile_size` 设为 256。下表是 Block Swap 上限，内存规划器会根据片长与可用资源下调。

| 使用场景 | 每批专家数 | token_chunk | 内存缓存 GiB | 显存缓存 GiB |
|---|---:|---:|---:|---:|
| 主分支自动配置 | 0 | 0 | -1 | -1 |
| 32 GiB 显存、128 GiB 内存，5 至 10 秒起步 | 32 | 1024 | 32 | 10 |
| 同一硬件，15 秒 | 32 | 1024 | 32 | 6 |
| 内存紧张时排查 | 8 | 256 | 0 | 0 |

前两项的 0 表示自动，后两项的 0 表示关闭对应缓存。显存不足先减显存缓存，系统内存紧张先减内存缓存，必要时关闭预取。测速时固定模型、提示词、种子和其余参数，只切换采样器，同时记录预热后多步平均耗时与完整出片耗时。要恢复原版预取，换回 MAGI-2 Sampler。

### 旧版实测与验证范围

以下是 [旧版独立节点](https://github.com/slmonker/ComfyUI-MAGI2Wrapper/tree/standalone-c6e1456/standalone/Magi2DualPrefetch) 在 RTX 5090 D、32 GiB 显存、128 GiB 内存上的记录。使用 INT4 ConvRot、16 步、12.5 fps。总耗时包含外部 RTX 两倍补帧与保存，不含排队。三次使用不同提示词，不能据此推算主分支相对上游的提速比例。

| 目标时长 | 分辨率 | 专家数 / token_chunk | 内存 / 显存缓存 GiB | 总耗时 |
|---|---|---|---|---|
| 5 秒 | 848 × 480 | 64 / 2048 | 48 / 16 | 35 分 15 秒 |
| 10 秒 | 480 × 848 | 32 / 1024 | 32 / 10 | 40 分 15 秒 |
| 15 秒 | 848 × 480 | 32 / 1024 | 32 / 6 | 1 小时 11 分 58 秒 |

另一次 10 秒任务采用 64 / 2048、48 / 12 GiB，在第 4 步后中断，原因未确定。主分支已验证 ComfyUI 节点加载、工作流与 API 对应关系、CUDA 数据传输及四批真实 INT4 专家权重，尚未完成整条视频的生成测试。

**许可与署名**　请遵守 [MAGI Model Community License](LICENSE) 第三、四、五节及附件一的使用、训练和再分发限制。商用须另获 Sand AI 书面授权。保留 [原作者声明](NOTICE)、[第三方许可](THIRD_PARTY_LICENSES.md) 和 [上游原文档](UPSTREAM.md)。
