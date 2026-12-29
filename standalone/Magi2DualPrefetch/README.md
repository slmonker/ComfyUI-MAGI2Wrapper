# MAGI-2 Dual Prefetch · standalone edition

**Archived version for [mesmerlord/ComfyUI-MAGI2Wrapper at c6e1456](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/c6e145620bb0196563171111b0220144d55d9bde)**. For current installations, use the [integrated fork on main](https://github.com/slmonker/ComfyUI-MAGI2Wrapper) instead.

This directory contains the original standalone sampler. Copy the whole `Magi2DualPrefetch` directory next to the matching upstream wrapper under `ComfyUI/custom_nodes/`. Restart ComfyUI, then load a JSON from [example_workflows](example_workflows). Supply a first frame for I2V. Keep the original loader, text encoder, frame encoder and decoder. Do not install this add-on alongside the integrated fork. Both register `MAGI2DualPrefetchSampler`. Newer loaders return additional fields that this archived version cannot unpack.

Compared with c6e1456, `__init__.py` registers a separate sampler, `backend/weights.py` stages up to two batches with two workers and skips the pool for GPU-resident banks, and `backend/sampler.py` labels timings. Other backend files come from the matching upstream revision. Use prefetch and grouped MM, 32 experts, 1024 tokens, 32 GiB RAM cache and 10 GiB VRAM cache as a starting point on a 32 GiB GPU with 128 GiB RAM at 480p for 10 s. For 15 s try 6 GiB VRAM cache. Reduce cache sizes on smaller systems. Disable prefetch to compare.

**Use restrictions apply.** Read the [MAGI Model Community License](LICENSE), including Annex 1 and Section V.2, [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_LICENSES.md). Commercial use requires separate written permission from Sand AI. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

## 中文说明

此目录存放基于上游 c6e1456 的独立采样节点，供旧版复现使用。新版请使用 [main 集成版](https://github.com/slmonker/ComfyUI-MAGI2Wrapper)。请勿同时加载两个版本，节点名称相同。新版模型加载器会返回更多字段，旧独立节点无法直接解包。

将本目录 `Magi2DualPrefetch` 放入 `ComfyUI/custom_nodes/`，与匹配版本的原插件并列。重启后拖入 [示例](example_workflows)，图生视频需自行选择首帧。模型加载、文本编码、首帧编码和解码沿用原节点。独立版主要增加双工作线程、两批预取上限、显存命中跳过后台读取，以及单独的采样计时标记。

32 GiB 显存、128 GiB 内存的 480p、10 秒任务，可从每批 32 个专家、1024 个 token、32 GiB 内存缓存、10 GiB 显存缓存开始。15 秒可先将显存缓存降至 6 GiB。开启预取和快速分组计算，关闭预取可做对照。请遵守 [许可协议](LICENSE) 的使用、训练及再分发限制，商用需另获 Sand AI 书面授权。
