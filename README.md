# Triton 算子学习项目

本项目提供了一套精简的 Triton 学习代码，帮助你掌握 GPU 算子开发的核心技术。

## 📁 项目结构

```
Triton/
├── 01_vector_add.py              # 向量加法 - Triton 入门
├── 02_matrix_multiplication.py   # 矩阵乘法 - 分块计算
├── 03_softmax.py                 # Softmax - 归约操作
├── 04_layer_norm.py              # Layer Normalization - 复杂算子
├── 05_fused_attention.py         # Flash Attention - 算子融合
├── run_all_tests.py              # 一键运行所有测试
└── README.md                     # 项目说明
```

---

## 📚 代码详解

### 01_vector_add.py - 向量加法

**学习要点：**
- `@triton.jit` 装饰器的基本使用
- `tl.program_id()` 获取当前 block ID
- `tl.load` / `tl.store` 内存读写操作
- `mask` 防止内存越界访问
- kernel 启动语法 `kernel[grid](...)`

**核心逻辑：**
```python
pid = tl.program_id(0)                          # 获取当前 block 编号
block_start = pid * BLOCK_SIZE                  # 计算起始位置
offsets = block_start + tl.arange(0, BLOCK_SIZE) # 生成偏移数组
mask = offsets < n_elements                     # 越界保护
x = tl.load(x_ptr + offsets, mask=mask)         # 加载数据
```

**适用场景：** 逐元素操作（element-wise），如 ReLU、Dropout、Scale 等

---

### 02_matrix_multiplication.py - 矩阵乘法

**学习要点：**
- 2D grid 启动 kernel (`program_id(0)` 和 `program_id(1)`)
- 分块（Tiling）技术减少内存访问
- `tl.dot()` 矩阵乘法指令
- 步长（stride）处理非连续内存

**核心逻辑：**
```python
pid_m = tl.program_id(0)    # block 在行维度的坐标
pid_n = tl.program_id(1)    # block 在列维度的坐标

# 分块循环：外层遍历 K 维度
for k in range(0, K, BLOCK_K):
    a = tl.load(a_ptrs, mask=a_mask)  # 加载 A 的 block
    b = tl.load(b_ptrs, mask=b_mask)  # 加载 B 的 block
    acc += tl.dot(a, b)                # 矩阵乘法累加
```

**适用场景：** 矩阵运算、线性层、卷积等计算密集型操作

---

### 03_softmax.py - Softmax

**学习要点：**
- Online Softmax 算法（数值稳定性）
- 多轮遍历数据（先求 max，再求和）
- 归约操作 `tl.max()` / `tl.sum()`
- 行级并行处理

**核心逻辑：**
```python
# 第一轮：求最大值（防止 exp 溢出）
for block_start in range(0, n_cols, BLOCK_SIZE):
    x = tl.load(row_start_ptr + offsets, mask=mask)
    m_i = tl.maximum(m_i, tl.max(x, axis=0))

# 第二轮：计算 exp(x - max) 的和
for block_start in range(0, n_cols, BLOCK_SIZE):
    z = tl.exp(x - m_i)
    l_i += tl.sum(z, axis=0)

# 第三轮：计算 softmax 结果
output = tl.exp(x - m_i) / l_i
```

**适用场景：** 注意力机制、分类输出、概率分布计算

---

### 04_layer_norm.py - Layer Normalization

**学习要点：**
- 均值和方差的在线计算
- 融合多个操作到一个 kernel
- 可学习参数（weight、bias）的处理
- 保存中间结果供反向传播使用

**核心逻辑：**
```python
# 公式：y = (x - mean) / sqrt(var + eps) * weight + bias

# Step 1: 计算均值
_mean = tl.sum(x) / N

# Step 2: 计算方差
_var = tl.sum((x - _mean) ** 2) / N

# Step 3: 归一化 + 仿射变换
rstd = 1 / tl.sqrt(_var + eps)
output = (x - _mean) * rstd * weight + bias
```

**适用场景：** Transformer 层归一化、Batch Normalization、RMSNorm 等

---

### 05_fused_attention.py - Flash Attention（简化版）

**学习要点：**
- 算子融合减少内存访问（HBM 瓶颈）
- Q/K/V 矩阵的分块计算
- Softmax 与矩阵乘法的融合
- Online softmax in attention

**核心逻辑：**
```python
# 外层：遍历 K,V 的 block
for start_n in range(0, N, BLOCK_N):
    k = tl.load(k_ptrs)  # 加载 K block
    v = tl.load(v_ptrs)  # 加载 V block
    
    # 计算 S = Q @ K^T
    s = tl.dot(q, k.T)
    
    # Online softmax
    m_new = tl.maximum(m, tl.max(s))
    p = tl.exp(s - m_new)
    
    # 更新输出
    acc = acc * tl.exp(m - m_new) + tl.dot(p, v)
    m = m_new
```

**适用场景：** Transformer 注意力机制、大模型推理加速

---

## 🚀 快速开始

### 1. 环境要求

```bash
# Python 3.9+
# PyTorch 2.0+ (CUDA版本)
# Triton 3.0+
```

### 2. 运行单个示例

```bash
# 向量加法
python 01_vector_add.py

# 矩阵乘法
python 02_matrix_multiplication.py

# 其他示例类似...
```

### 3. 运行所有测试

```bash
python run_all_tests.py
```

---

## 🎓 学习路径

| 阶段 | 文件 | 难度 | 学习重点 |
|------|------|------|----------|
| 1 | `01_vector_add.py` | ⭐ | Kernel 基本结构、内存访问 |
| 2 | `02_matrix_multiplication.py` | ⭐⭐ | 2D grid、分块计算 |
| 3 | `03_softmax.py` | ⭐⭐ | 归约操作、数值稳定性 |
| 4 | `04_layer_norm.py` | ⭐⭐⭐ | 多步计算、参数处理 |
| 5 | `05_fused_attention.py` | ⭐⭐⭐⭐ | 算子融合、内存优化 |

---

## 🔧 核心 API 速查

| API | 说明 | 示例 |
|-----|------|------|
| `@triton.jit` | JIT 编译装饰器 | `@triton.jit def kernel(...)` |
| `tl.program_id(axis)` | 获取当前 block ID | `pid = tl.program_id(0)` |
| `tl.arange(start, end)` | 创建索引数组 | `offsets = tl.arange(0, 1024)` |
| `tl.load(ptr, mask)` | 加载数据 | `x = tl.load(ptr + offsets, mask=mask)` |
| `tl.store(ptr, val, mask)` | 存储数据 | `tl.store(ptr + offsets, x, mask=mask)` |
| `tl.dot(a, b)` | 矩阵乘法 | `c = tl.dot(a, b)` |
| `tl.max(x, axis)` | 最大值归约 | `m = tl.max(x, axis=0)` |
| `tl.sum(x, axis)` | 求和归约 | `s = tl.sum(x, axis=0)` |
| `tl.exp(x)` | 指数函数 | `y = tl.exp(x)` |
| `triton.cdiv(a, b)` | 向上取整除法 | `n = triton.cdiv(100, 32)  # 4` |

---

## 💡 编程模式

### 1. 基本 Kernel 结构

```python
@triton.jit
def my_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # 1. 获取当前 block 的坐标
    pid = tl.program_id(0)
    
    # 2. 计算当前 block 负责的数据范围
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    
    # 3. 创建 mask 防止越界
    mask = offsets < n_elements
    
    # 4. 加载数据
    x = tl.load(input_ptr + offsets, mask=mask)
    
    # 5. 计算
    y = x * 2  # 你的计算逻辑
    
    # 6. 存储结果
    tl.store(output_ptr + offsets, y, mask=mask)
```

### 2. Kernel 启动

```python
# 计算 grid 大小
grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)

# 启动 kernel
my_kernel[grid](input, output, n_elements, BLOCK_SIZE=1024)
```

---

## 🛠️ 调试技巧

### 1. 使用 device_print

```python
@triton.jit
def kernel(...):
    pid = tl.program_id(0)
    if pid == 0:  # 只在第一个 block 打印
        tl.device_print("debug:", x)
```

### 2. 小数据验证

```python
# 先用小数据测试
x = torch.randn(16, device='cuda')
triton_result = my_kernel(x)
torch_result = x * 2  # 参考实现
assert torch.allclose(triton_result, torch_result)
```

### 3. 对比 PyTorch

所有示例都包含与 PyTorch 的性能对比和精度验证。

---

## 📖 推荐资源

- [Triton 官方文档](https://triton-lang.org/)
- [Triton GitHub](https://github.com/triton-lang/triton)
- [Flash Attention 论文](https://arxiv.org/abs/2205.14135)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)

---

Happy Coding! 🚀
