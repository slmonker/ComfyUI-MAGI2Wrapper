# ComfyUI-MAGI2Wrapper · standalone sampler archive

This is a fork of [mesmerlord/ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) at [c6e1456](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/commit/c6e145620bb0196563171111b0220144d55d9bde). It preserves the original wrapper together with a separate **[Magi2DualPrefetch add-on](standalone/Magi2DualPrefetch)**. The add-on uses two workers and a bounded queue for CUDA expert batches. The wrapper at the repository root still uses its original sampler.

[Installation, differences and settings](standalone/Magi2DualPrefetch) · [Original documentation](UPSTREAM.md) · [Current integrated fork](https://github.com/slmonker/ComfyUI-MAGI2Wrapper/tree/main)

**Use restrictions apply.** The [MAGI Model Community License](LICENSE), including Annex 1, training restrictions and commercial use terms, applies to this fork. Commercial use requires separate written permission from Sand AI. See [NOTICE](NOTICE). Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

## 中文说明

这是基于上游 c6e1456 的存档分支。根目录保留原始 Wrapper，新增的 [独立双线程采样节点](standalone/Magi2DualPrefetch) 需要单独复制到 custom_nodes。安装与参数建议见该目录的中英文说明。新安装建议改用 [main 集成版](https://github.com/slmonker/ComfyUI-MAGI2Wrapper/tree/main)，两版请勿同时加载。原许可协议及使用限制继续适用。
