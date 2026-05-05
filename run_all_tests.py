"""
运行所有 Triton 示例测试
"""

import sys
import torch


def check_environment():
    """检查环境配置"""
    print("=" * 60)
    print("Triton 环境检查")
    print("=" * 60)
    
    # 检查 CUDA
    if torch.cuda.is_available():
        print(f"✓ CUDA 可用")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA 版本: {torch.version.cuda}")
        print(f"  PyTorch 版本: {torch.__version__}")
    else:
        print("✗ CUDA 不可用")
        return False
    
    # 检查 Triton
    try:
        import triton
        print(f"✓ Triton 已安装 (版本: {triton.__version__})")
    except ImportError:
        print("✗ Triton 未安装")
        return False
    
    print()
    return True


def run_all_tests():
    """运行所有测试"""
    if not check_environment():
        print("环境检查失败，请检查配置")
        sys.exit(1)
    
    print("=" * 60)
    print("开始运行 Triton 示例测试")
    print("=" * 60)
    print()
    
    # 导入并运行所有测试
    tests = [
        ("01_vector_add.py", "向量加法"),
        ("02_matrix_multiplication.py", "矩阵乘法"),
        ("03_softmax.py", "Softmax"),
        ("04_layer_norm.py", "Layer Normalization"),
        ("05_fused_attention.py", "Flash Attention"),
    ]
    
    for filename, name in tests:
        try:
            print(f"正在运行: {name}")
            exec(open(filename, encoding='utf-8').read())
        except Exception as e:
            print(f"✗ {name} 运行失败: {e}")
        print()


if __name__ == "__main__":
    run_all_tests()
