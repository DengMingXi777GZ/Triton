import torch

import triton
import triton.language as tl

#先写内核算子
@trion.jit
def vector_add_kernel(x_ptr,y_ptr,output_ptr,n,BLOCK_SIZE:tl.constexpr):
    """
    向量加法 Kernel
    """
    #先取当前的pid
    pid=tl.program_id(0)
    #再计算当前要处理的范围
    block_start=pid*BLOCK_SIZE
    offsets=block_start+tl.arange(0,BLOCK_SIZE)
    print('block_start:',block_start)
    print('tl.arange(0,BLOCK_SIZE):',tl.arange(0,BLOCK_SIZE))
    print('offsets:',offsets)
    #再做越界化处理
    mask=offsets<n_elements

    #从全局内存里加载数据
    x=tl.load(x_ptr+offsets,mask=mask)
    y=tl.load(y_ptr+offsets,mask=mask)
    #执行加法运算
    output=x+y
    #将结果写回全局内存
    tl.store(output_ptr+offsets,output,mask=mask)
    #tl.score第一个输入是当前线程的偏移量，第二个输入是当前线程的输出
    

#再基于核心算子编写Triton的算法函数，这个也是我最终要交付的东西
def vector_add_triton(x,y):
    """
    使用 Triton 实现的向量加法,输入需要是torch向量
    """

    #先确保输入输出都在GPU上
    if not x.is_cuda():
        x=x.to('cuda')
    if not y.is_cuda():
        y=y.to('cuda')
    
    output=empty_like(x) #先创建一个空输出，划定好区域

    n=output.numel() #获取输出的元素数量

    #定义BLOCK_SIZE
    BLOCK_SIZE=128

    #去计算grid(有多少个块)
    grid= lambda meta: (triton.ceil_div(n,meta['BLOCK_SIZE']),)#cdiv向上整除法
    #lambda表达式，返回一个元组，第一个元素是grid的维度，第二个元素是block的维度
    #meta 的作用 ：让 Triton 在编译阶段就知道 BLOCK_SIZE 的值，从而计算出需要启动多少个 block。
    print('grid:',grid)
    #启动算子
    vector_add_kernel[grid](x, y, output, n, BLOCK_SIZE=BLOCK_SIZE)
    #[grid] 是 Triton 特殊的 kernel 启动语法
    return output


#测试函数
def test_vector_add():
    """
    测试向量加法
    """
    print("=" * 60)
    x = torch.randn(1024, device="cuda")
    y = torch.randn(1024, device="cuda")
    output = vector_add_triton(x, y)
    print(output)
# 验证结果
    max_diff = torch.max(torch.abs(output - x + y))
    print(f"输入大小: {size}")
    print(f"最大误差: {max_diff:.6f}")
    print(f"测试结果: {'✓ 通过' if max_diff < 1e-5 else '✗ 失败'}")
    
    # 性能基准测试
    print("\n性能对比:")
    ms_torch = triton.testing.do_bench(lambda: x + y)
    ms_triton = triton.testing.do_bench(lambda: vector_add_triton(x, y))
    
    print(f"PyTorch: {ms_torch:.3f} ms")
    print(f"Triton:  {ms_triton:.3f} ms")
    print(f"加速比:  {ms_torch/ms_triton:.2f}x")
    print()


if __name__ == "__main__":
    # 检查 CUDA 是否可用
    if not torch.cuda.is_available():
        print("警告: CUDA 不可用，请在 GPU 环境下运行此示例")
    else:
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
        test_vector_add()
