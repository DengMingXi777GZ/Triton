# Project 2：ServingLab

## 一句话

用一个可测试 simulator 解释 KV block、continuous batching 与 SLO 权衡，再用真实 vLLM 服务验证哪些简化假设成立。

## Part A：纯 Python simulator（无 GPU 可做）

- `BlockPool`：allocate/free/refcount，防 double-free/leak。
- request 生命周期：waiting/running/preempted/finished。
- prefill/decode token budget、chunked prefill、priority/preemption。
- prefix block sharing 与 copy-on-write 的简化模型。
- workload trace：arrival、prompt length、output length、priority。
- metrics：queue/E2E、TTFT、TPOT、throughput、goodput、KV utilization/fragmentation。

用 property tests 验证 block conservation；用三类 workload 画 trade-off。明确它不是 vLLM 的逐行重写。

## Part B：真实服务

在独立 vLLM 环境选择能放进 8 GiB 的小模型，扫 arrival/concurrency、input/output length、memory utilization、chunked prefill 配置。保存 `vllm bench serve` JSON 与时间线。

## 验收

- 能预测并解释某次配置对 TTFT/TPOT 的相反影响。
- 给出同时满足两个 SLO 的最大 concurrency 和 goodput，不只报 token/s。
- 至少一次 OOM/worker failure/overload 故障注入，说明 observability 与恢复策略。
- 将一个 kernel microbenchmark 映射到 E2E trace，解释 Amdahl 上限。
- 输出一页 capacity/cost model；未知云价格用变量，不编造。
