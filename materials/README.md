# 外部教材缓存

本目录只缓存上游仓库，不把第三方源码提交进作品集。这样可以保留原许可证、来源与提交历史。

运行 `python scripts/fetch_materials.py` 会 shallow-fetch 并固定以下材料。已存在的缓存会先校验 origin、HEAD、dirty 状态与 sparse 内容；只有明确传 `--update` 才重新抓取，避免把中断残留当成可复现教材。

- `gpu-mode/Triton-Puzzles`：无 GPU 也能练的交互式 Triton puzzles。
- `triton-lang/triton`：仅做 sparse checkout，取官方 tutorial 源码、测试和文档。
- `vllm-project/vllm`：仅做 sparse checkout，取贡献指南、设计文档、kernel 测试与 benchmark 入口。

固定提交是“可复现实验快照”，不代表永远最新。每个月先读上游 release notes，再有意识地升级。
