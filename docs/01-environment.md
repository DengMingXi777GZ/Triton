# 环境路线：先让反馈环可靠

## 本机快照（2026-08-20）

| 层 | 现状 | 决策 |
|---|---|---|
| GPU | RTX 5060，SM 12.0，8 GiB；驱动 581.80，暴露 CUDA 13.0 | 足够完成单卡 kernel 与小模型实验；大型/多卡实验租云 GPU |
| Windows CUDA | Toolkit 12.8 / nvcc 12.8.61 | 只做快速备线，不作为上游贡献的权威环境 |
| Conda `base` | Torch 2.5.1+cu124、Triton Windows 3.6；依赖冲突且 Torch 不含 sm_120 | 不使用、不修补 |
| Conda `deepl` | Torch 2.9.1+cu128 能识别 sm_120；Triton Windows 3.6 与 Torch 版本表不匹配 | 只能临时探路，不能产出正式 benchmark |
| WSL2 | Ubuntu 24.04、Python 3.12、uv 可用 | 课程主线；仓库与编译 cache 放 ext4 |
| WSL GPU | `/dev/dxg` 存在，但 `nvidia-smi` 与 `cuInit(0)` 卡死，dxgkrnl 报错 | P0 阻塞，先修复再安装课程 GPU 环境 |

官方 Triton 的生产支持主线是 Linux；vLLM 也不原生支持 Windows。因此简历/PR 中只把 Linux 或上游 CI 的结果当作权威结果。原生 Windows 的 `triton-windows` 可以加速早期反馈，但结论必须在 Linux 复核。

## P0：修复 WSL GPU 桥接

以下步骤会中止 WSL 内进程，请先保存其他 WSL 工作。在管理员 PowerShell 中执行：

```powershell
wsl --status
wsl --version
wsl --shutdown
```

然后完整重启 Windows。进入 Ubuntu 后验收：

```bash
ls -l /dev/dxg /usr/lib/wsl/lib/libcuda.so*
timeout 10s /usr/lib/wsl/lib/nvidia-smi -L
dmesg | grep -Ei 'dxg|nvrm' | tail -n 50
```

通过标准：`nvidia-smi -L` 在数秒内列出 RTX 5060，而不是超时。若仍卡死：

1. 在 Windows 更新 WSL 与 NVIDIA 驱动，随后再次 `wsl --shutdown` 并重启；记录升级前后版本。
2. 不要在 WSL 内安装 Linux NVIDIA 显示驱动。WSL 使用 Windows 主机驱动映射出的 `libcuda.so`；混装驱动会破坏桥接。
3. 若 Windows 10 22H2 + 当前 WSL/kernel/驱动组合持续出现 `dxgkio_query_adapter_info`，优先尝试一组已验证的 WSL kernel/驱动组合；长期建议迁移 Windows 11 或独立 Linux GPU 主机。
4. 把命令、超时、`dmesg`、Windows/WSL/driver 版本整理成最小故障报告。这本身就是一次有效的 infra debugging 练习。

权威参考：[NVIDIA CUDA on WSL User Guide](https://docs.nvidia.com/cuda/wsl-user-guide/)。

## P1：建立 Linux 主环境

不要在 `/mnt/e` 长期编译 Triton/vLLM。DrvFS/9p 的大量小文件性能远差于 WSL ext4。课程源码可以先保留在本目录；正式开发时把 Git 仓库 clone 到类似 `/home/deng/src/triton-infra-camp`，Windows 通过 `\\wsl$\Ubuntu-24.04\home\deng\src\...` 访问。

在 ext4 仓库根目录运行：

```bash
bash scripts/bootstrap_wsl.sh
source .venv/bin/activate
python scripts/doctor.py --require-gpu --smoke-test
python -m pytest -q
```

脚本默认使用 Python 3.12、PyTorch 2.13.0 的 CUDA 13.0 wheel。PyTorch 2.13 的 Linux CUDA 13.0 构建支持 Blackwell/SM 12.0；如果驱动或上游兼容性要求不同，显式覆盖并记录：

```bash
TORCH_VERSION=2.9.1 TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 \
  bash scripts/bootstrap_wsl.sh
```

不要在课程环境中单独“追新” Triton。先让 PyTorch 安装其匹配版本，记录 `torch.__version__`、`triton.__version__`、driver、GPU、commit；研究 Triton main/compiler 时另建 `.venv-triton-dev`。

安装后保存证据：

```bash
python scripts/doctor.py --require-gpu --smoke-test > artifacts/env.txt
python - <<'PY'
import torch, triton
print(torch.__version__, triton.__version__)
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
PY
```

## P1 备线：GPU 修好前今天就能做什么

- 完成 Lab 00、性能数学的 CPU tests、CUDA/roofline 阅读。
- `python scripts/fetch_materials.py triton-puzzles`，用 Triton interpreter 完成可运行的 puzzles（需要能安装 Triton 的 Linux 环境；也可用 Colab）。
- 读 vLLM 架构并实现纯 Python 的 KV block/scheduler 模拟，不需要模型或 GPU。
- 若必须用原生 Windows，创建全新隔离环境并按 `triton-windows` 兼容表选择成对版本；不要复用 `base`/`deepl`，也不要把结果写成正式 Linux 性能结论。

非官方备线参考：[triton-windows compatibility table](https://github.com/triton-lang/triton-windows/blob/readme/README.md)。

## P2：vLLM 独立环境

vLLM 对 Torch/CUDA/ABI 的约束变化快，和纯 Triton 课程环境分开：

```bash
uv venv --python 3.12 --seed .venv-vllm
source .venv-vllm/bin/activate
uv pip install vllm --torch-backend=auto
python -c "import vllm; print(vllm.__version__)"
```

做 Python-only 上游修改时，官方提供预编译依赖复用方式：

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
VLLM_USE_PRECOMPILED=1 uv pip install --editable . --torch-backend=auto
```

修改 C++/CUDA/kernel 时必须完整构建；需要 GCC/G++ ≥ 11.3，并用 `MAX_JOBS`、ccache 控制 16 GiB WSL 内存压力。安装方式以当日 [vLLM GPU installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) 为准。

## 本地与云端的边界

RTX 5060 8 GiB 适合：elementwise/reduction、softmax、matmul、小 attention、autotune、torch.compile、小模型单卡服务。它不适合为 H100/B200、HBM、NVLink、MIG、NCCL/RDMA、多卡并行或大 KV cache 下结论。

课程第 19 和 23 周各安排一次 4–8 小时云端窗口：第一次 A100/H100 做 Nsight 与多卡通信；第二次 H100/B200（预算允许时）复核 capstone。云实例关机前导出代码、环境、原始数据和 profiler 报告；设置预算告警，不把模型权重重复下载时间算进实验窗口。
