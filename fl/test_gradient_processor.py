"""
梯度处理模块测试脚本

用于验证梯度处理的各个步骤是否正确实现
"""

import torch
import numpy as np
from gradient_processor import GradientProcessor


def test_gradient_computation():
    """测试梯度计算"""
    print("=" * 60)
    print("Test 1: Gradient Computation")
    print("=" * 60)
    
    # 创建模拟数据
    global_state = {
        'layer1.weight': torch.randn(10, 5),
        'layer1.bias': torch.randn(10),
        'layer2.weight': torch.randn(20, 10),
        'layer2.bias': torch.randn(20),
    }
    
    local_states = [
        {
            'layer1.weight': torch.randn(10, 5),
            'layer1.bias': torch.randn(10),
            'layer2.weight': torch.randn(20, 10),
            'layer2.bias': torch.randn(20),
        }
        for _ in range(5)
    ]
    
    processor = GradientProcessor()
    gradients = processor.compute_gradients(global_state, local_states)
    
    print(f"✓ Computed {len(gradients)} client gradients")
    print(f"✓ Gradient keys: {list(gradients[0].keys())}")
    return True


def test_module_split():
    """测试模块拆分（关键功能）"""
    print("\n" + "=" * 60)
    print("Test 2: Module Split (Critical)")
    print("=" * 60)
    
    # 创建类似 Faster R-CNN 的参数结构
    global_state = {
        # Backbone (extractor)
        'extractor.conv1.weight': torch.randn(64, 3, 3, 3),
        'extractor.conv2.weight': torch.randn(64, 64, 3, 3),
        'vgg.conv3.weight': torch.randn(128, 64, 3, 3),
        
        # Classification head
        'head.score_fc.weight': torch.randn(21, 4096),
        'head.cls_classifier.weight': torch.randn(21, 1024),
        
        # Regression head
        'head.loc_fc.weight': torch.randn(84, 4096),
        'rpn.conv.weight': torch.randn(512, 512, 3, 3),
        'rpn.loc.weight': torch.randn(36, 512, 1, 1),
        'bbox_pred.weight': torch.randn(84, 2048),
    }
    
    local_states = [
        {k: v + torch.randn_like(v) * 0.01 for k, v in global_state.items()}
        for _ in range(5)
    ]
    
    processor = GradientProcessor()
    gradients = processor.compute_gradients(global_state, local_states)
    module_grads = processor.split_into_modules(gradients)
    
    print(f"✓ Backbone parameters: {len(module_grads['backbone'])} clients")
    print(f"✓ Cls head parameters: {len(module_grads['cls_head'])} clients")
    print(f"✓ Reg head parameters: {len(module_grads['reg_head'])} clients")
    
    # 验证拆分是否合理
    assert len(module_grads['backbone'][0]) > 0, "Backbone should not be empty"
    assert len(module_grads['cls_head'][0]) > 0, "Cls head should not be empty"
    assert len(module_grads['reg_head'][0]) > 0, "Reg head should not be empty"
    
    print("✓ Module split successful!")
    return True


def test_norm_extraction():
    """测试范数提取（检测 BBox 攻击）"""
    print("\n" + "=" * 60)
    print("Test 3: Norm Extraction (BBox Attack Detection)")
    print("=" * 60)
    
    # 创建正常梯度
    normal_grads = [torch.randn(100) for _ in range(4)]
    
    # 创建一个异常梯度（BBox 攻击 - 放大 5 倍）
    attack_grad = torch.randn(100) * 5.0
    all_grads = normal_grads + [attack_grad]
    
    processor = GradientProcessor()
    norms = processor.extract_norm_features(all_grads)
    
    print(f"✓ Normal client norms: {norms[:4]}")
    print(f"✓ Attack client norm:  {norms[4]:.4f}")
    print(f"✓ Max norm index: {np.argmax(norms)} (should be 4 for attack)")
    
    # 验证攻击客户端的范数最大
    assert np.argmax(norms) == 4, "Attack client should have largest norm"
    print("✓ BBox attack detection successful!")
    return True


def test_l2_normalization():
    """测试 L2 归一化（检测方向攻击）"""
    print("\n" + "=" * 60)
    print("Test 4: L2 Normalization (Direction Analysis)")
    print("=" * 60)
    
    # 创建两个不同方向的梯度
    grad1 = torch.randn(100)
    grad2 = -grad1  # 完全相反的方向
    
    processor = GradientProcessor()
    normalized, norms = processor.l2_normalize([grad1, grad2])
    
    # 计算归一化后的点积（应该是 -1）
    cosine_sim = torch.dot(normalized[0], normalized[1]).item()
    
    print(f"✓ Original grad1 norm: {torch.norm(grad1).item():.4f}")
    print(f"✓ Normalized grad1 norm: {torch.norm(normalized[0]).item():.4f}")
    print(f"✓ Cosine similarity: {cosine_sim:.4f} (should be close to -1)")
    print(f"✓ Per-client norms: {norms}")
    
    assert abs(torch.norm(normalized[0]).item() - 1.0) < 1e-6, "L2 norm should be 1"
    assert cosine_sim < -0.99, "Opposite directions should have negative correlation"
    assert len(norms) == 2, "Should return norms for each client"
    print("✓ L2 normalization successful!")
    return True


def test_truncated_svd():
    """测试 Truncated SVD 降维（使用 Incremental PCA）"""
    print("\n" + "=" * 60)
    print("Test 5: Truncated SVD (Dimensionality Reduction)")
    print("=" * 60)
    
    # 高维数据 - 需要足够多样本才能降到 100 维
    high_dim_data = torch.randn(200, 1000)  # 200 clients, 1000 dimensions
    
    processor = GradientProcessor(n_components=100)
    projected = processor.truncated_svd(high_dim_data)
    
    print(f"✓ Original shape: {high_dim_data.shape}")
    print(f"✓ Projected shape: {projected.shape}")
    print(f"✓ Dimension reduced: {high_dim_data.shape[1]} -> {projected.shape[1]}")
    
    assert projected.shape == (200, 100), f"Projected shape should be (200, 100), got {projected.shape}"
    print("✓ Truncated SVD successful!")
    return True


def test_cosine_similarity():
    """测试余弦相似度矩阵（检测 Class/Objn 攻击）"""
    print("\n" + "=" * 60)
    print("Test 6: Cosine Similarity Matrix (Class/Objn Attack Detection)")
    print("=" * 60)
    
    # 创建 5 个客户端的归一化梯度
    # 前 4 个相似，第 5 个异常（Class 攻击）
    base = torch.randn(100)
    base = base / torch.norm(base)
    
    normal_grads = [base + torch.randn(100) * 0.1 for _ in range(4)]
    normal_grads = [g / torch.norm(g) for g in normal_grads]
    
    attack_grad = -base  # 完全相反的方向（Class 攻击）
    
    all_grads = torch.stack(normal_grads + [attack_grad])
    
    processor = GradientProcessor()
    sim_matrix = processor.compute_cosine_similarity(all_grads)
    
    print(f"✓ Similarity matrix shape: {sim_matrix.shape}")
    print(f"✓ Client 4 vs others: {sim_matrix[4, :4]} (should be negative)")
    print(f"✓ Client 0-3 similarity: {sim_matrix[0, 1]:.4f} (should be positive)")
    
    # 验证攻击客户端与其他客户端方向相反
    assert np.all(sim_matrix[4, :4] < 0), "Attack client should have negative correlation"
    assert sim_matrix[0, 1] > 0, "Normal clients should have positive correlation"
    print("✓ Class attack detection successful!")
    return True


def test_full_pipeline():
    """测试完整流程"""
    print("\n" + "=" * 60)
    print("Test 7: Full Pipeline Integration")
    print("=" * 60)
    
    # 创建模拟的模型参数
    global_state = {
        'extractor.conv1.weight': torch.randn(64, 3, 3, 3),
        'extractor.conv2.weight': torch.randn(64, 64, 3, 3),
        'head.score_fc.weight': torch.randn(21, 4096),
        'head.loc_fc.weight': torch.randn(84, 4096),
        'rpn.conv.weight': torch.randn(512, 512, 3, 3),
    }
    
    # 创建 5 个客户端的本地模型
    local_states = [
        {k: v + torch.randn_like(v) * 0.01 for k, v in global_state.items()}
        for _ in range(5)
    ]
    
    processor = GradientProcessor()
    processed_data = processor.process_gradients(global_state, local_states)
    
    print(f"✓ Processed modules: {list(processed_data.keys())}")
    
    for module_name, data in processed_data.items():
        print(f"\n  Module: {module_name}")
        print(f"    - Norms shape: {data['norms'].shape}")
        print(f"    - Sim matrix shape: {data['sim_matrix'].shape}")
        
        assert 'norms' in data, f"Missing norms for {module_name}"
        assert 'sim_matrix' in data, f"Missing sim_matrix for {module_name}"
        assert len(data['norms']) == 5, f"Should have 5 norms for {module_name}"
        assert data['sim_matrix'].shape == (5, 5), f"Should have 5x5 sim matrix for {module_name}"
    
    print("\n✓ Full pipeline test passed!")
    return True


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("GRADIENT PROCESSOR TEST SUITE")
    print("=" * 60)
    
    tests = [
        ("Gradient Computation", test_gradient_computation),
        ("Module Split", test_module_split),
        ("Norm Extraction", test_norm_extraction),
        ("L2 Normalization", test_l2_normalization),
        ("Truncated SVD", test_truncated_svd),
        ("Cosine Similarity", test_cosine_similarity),
        ("Full Pipeline", test_full_pipeline),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            success = test_func()
            results.append((name, success))
        except Exception as e:
            print(f"\n❌ Test '{name}' failed: {str(e)}")
            results.append((name, False))
    
    # 打印总结
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{status}: {name}")
    
    total_passed = sum(1 for _, s in results if s)
    total_tests = len(results)
    print(f"\nTotal: {total_passed}/{total_tests} tests passed")
    
    if total_passed == total_tests:
        print("\n🎉 All tests passed! Gradient processor is ready.")
        return True
    else:
        print("\n⚠️  Some tests failed. Please check the implementation.")
        return False


if __name__ == '__main__':
    main()
