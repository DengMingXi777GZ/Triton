# Lab 06：KV Cache 地牢管理员（无 GPU）

PagedAttention 借鉴虚拟内存，把每个 sequence 的 KV cache 拆成固定 block。这个 lab 不重写 vLLM，而是先练最容易造成生产事故的 invariant：分配、共享引用、释放、OOM 原子性。

## Quest

1. 完成 `starter.BlockPool`；free blocks 的 refcount 必须为 0，allocated blocks 必须 >0。
2. `allocate(n)` 若空间不足必须完全不改变状态。
3. `retain/release` 先验证整个输入再修改，避免半次操作。
4. 模拟两条 sequence 共享 prefix：第一条结束时 block 不能提前回收，最后一个 owner 结束后必须全部回收。
5. 添加 randomized state-machine test：随机 allocate/retain/release 后每步运行 `assert_consistent`。

```text
python -m pytest labs/lab06_kv_block_pool/test_solution.py --impl starter -q
```

## 进阶

在 ServingLab 添加 `SequenceTable`、partial-block copy-on-write、token/block size、fragmentation、prefix hash。再阅读当前 vLLM `BlockPool/KVCacheManager` 源码，列出至少五个本模型省略的生产约束。

## 通关奖励：30 XP + `Cache Warden` 徽章
