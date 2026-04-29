"""
梯度处理模块 - 用于联邦学习中的异常检测

实现“模块解耦 + 双特征（幅值 + 方向）”的梯度处理流程：
- 使用原始梯度范数检测幅值异常（BBox 攻击）
- 使用 L2 归一化后梯度计算余弦相似度检测方向异常（Class/Objn 攻击）
- 严禁使用均值或标准化操作
- 使用 Truncated SVD 进行降维（内存友好，适合高维数据）
"""

import torch
import numpy as np
from typing import Dict, List, Tuple
from sklearn.decomposition import TruncatedSVD


class GradientProcessor:
    """
    梯度处理器 - 实现模块解耦的梯度特征提取
    
    核心设计原则：
    1. 双通道特征：norm（幅值）+ cosine（方向）
    2. 模块解耦：backbone / cls_head / reg_head 单独处理
    3. 不依赖全局统计量：不使用 mean, covariance, PCA
    4. 攻击可解释性：能定位到具体模块的攻击
    """
    
    def __init__(self, n_components: int = 100):
        """
        初始化梯度处理器
        
        Args:
            n_components: Truncated SVD 降维后的维度，默认 100
        """
        self.n_components = n_components
        self.svd = None  # Truncated SVD 模型
        
    def compute_gradients(self, global_state: Dict[str, torch.Tensor], 
                         local_states: List[Dict[str, torch.Tensor]]) -> List[Dict[str, torch.Tensor]]:
        """
        Step 1: 计算梯度（服务器端统一计算）
        
        grad = global_param - local_param
        
        ⚠️ 注意：
        - 必须服务器统一计算
        - 禁止客户端上传自定义梯度
        
        Args:
            global_state: 全局模型参数
            local_states: 各客户端本地模型参数列表
            
        Returns:
            gradients: 每个客户端的梯字典列表
        """
        gradients = []
        for local_state in local_states:
            client_grad = {}
            for key in global_state.keys():
                if key in local_state:
                    # 计算参数差作为梯度
                    client_grad[key] = global_state[key] - local_state[key]
            gradients.append(client_grad)
        return gradients
    
    def split_into_modules(self, gradients: List[Dict[str, torch.Tensor]]) -> Dict[str, List[torch.Tensor]]:
        """
        Step 2: 按模块拆分梯度（关键步骤！）
        
        将梯度拆分为三个模块：
        - backbone: extractor 相关参数（卷积 backbone）
        - cls_head: head 中的分类参数
        - reg_head: head 中的回归参数 + RPN 参数
        
        🎯 为什么必须拆分：
        - backbone 参数量巨大，会稀释 cls/reg 的攻击信号
        - Class 攻击主要影响 cls_head
        - BBox 攻击主要影响 reg_head
        - Objn 攻击主要影响 reg_head + RPN
        
        Args:
            gradients: 梯度列表
            
        Returns:
            module_grads: 按模块组织的梯度
                {
                    'backbone': [client1_grad, client2_grad, ...],
                    'cls_head': [...],
                    'reg_head': [...]
                }
        """
        module_keys = {
            'backbone': [],
            'cls_head': [],
            'reg_head': []
        }
        
        # 根据参数名自动分类
        if len(gradients) > 0:
            sample_keys = gradients[0].keys()
            for key in sample_keys:
                key_lower = key.lower()
                # 分类逻辑基于参数名称模式
                if 'extractor' in key_lower or 'conv' in key_lower or 'vgg' in key_lower:
                    module_keys['backbone'].append(key)
                elif 'score' in key_lower or 'cls' in key_lower or 'classifier' in key_lower:
                    module_keys['cls_head'].append(key)
                elif 'loc' in key_lower or 'bbox' in key_lower or 'reg' in key_lower or 'rpn' in key_lower:
                    module_keys['reg_head'].append(key)
                else:
                    # 默认归入 backbone
                    module_keys['backbone'].append(key)
        
        # 按模块组织梯度
        module_grads = {
            'backbone': [],
            'cls_head': [],
            'reg_head': []
        }
        
        for grad in gradients:
            for module_name, keys in module_keys.items():
                # ⭐ 关键修复：强制 CPU offload，避免 GPU OOM
                module_tensor_list = [grad[key].detach().cpu().flatten() for key in keys if key in grad]
                if len(module_tensor_list) > 0:
                    # 拼接该模块的所有参数为一个向量（在 CPU 上）
                    module_grad = torch.cat(module_tensor_list, dim=0)
                    module_grads[module_name].append(module_grad)
        
        return module_grads
    
    def build_module_matrix(self, module_grads: List[torch.Tensor]) -> torch.Tensor:
        """
        Step 3: 构建模块矩阵
        
        module_matrix.shape = [num_clients, param_dim]
        
        🎯 作用：
        - 统一做统计分析
        - 支持跨客户端比较
        
        Args:
            module_grads: 单个模块的梯度列表
            
        Returns:
            module_matrix: 模块矩阵
        """
        # 确保所有梯度维度一致
        num_clients = len(module_grads)
        if num_clients == 0:
            raise ValueError("No gradients provided")
            
        param_dim = module_grads[0].shape[0]
        
        # 构建矩阵
        module_matrix = torch.zeros(num_clients, param_dim)
        for i, grad in enumerate(module_grads):
            module_matrix[i] = grad
        
        return module_matrix
    
    def extract_norm_features(self, module_grads: List[torch.Tensor]) -> np.ndarray:
        """
        Step 4: 提取幅值特征（Norm）
        
        norms = ||g_i||_2
        
        🎯 专门用于检测：
        - BBox-Poison（核心攻击）
          攻击行为：gradients['bbox_pred'] *= 5.0
          👉 直接表现为：梯度范数异常增大
        
        ⚠️ 如果丢掉 norm：
        👉 BBox 攻击 100% 检测不到
        
        Args:
            module_grads: 单个模块的梯度列表
            
        Returns:
            norms: 每个客户端的梯度范数
        """
        norms = []
        for grad in module_grads:
            # 在 CPU 上计算范数，避免 GPU OOM
            grad_cpu = grad.detach().cpu()
            norm = torch.norm(grad_cpu, p=2).item()
            norms.append(norm)
        return np.array(norms)
    
    def l2_normalize(self, module_grads: List[torch.Tensor]) -> Tuple[List[torch.Tensor], np.ndarray]:
        """
        Step 5: L2 归一化（方向特征）
        
        g_normalized = g / ||g||_2
        
        🎯 专门用于检测：
        - Class-Poison: 标签错 → 分类梯度方向偏移
        - Objn-Poison: 前景消失 → 梯度整体方向异常
        
        ⚠️ 重要注意事项：
        - 保留原始梯度用于 norm 检测
        - 使用归一化梯度用于 cosine 检测
        - 严禁减均值：X - mean(X) （会被恶意客户端污染）
        - 严禁标准化：(g - mean) / std （会毁掉攻击信号）
        - **必须 per-client norm**（不能全局范数）
        
        Args:
            module_grads: 单个模块的梯度列表
            
        Returns:
            tuple: (normalized_grads, norms)
                - normalized_grads: L2 归一化后的梯度列表
                - norms: 每个客户端的梯度范数（用于幅值检测）
        """
        normalized_grads = []
        norms = []
        
        for grad in module_grads:
            # 转到 CPU 计算，避免 GPU OOM
            grad_cpu = grad.detach().cpu()
            
            # ✅ 关键修复：per-client norm（对当前 client 的所有参数求范数）
            # torch.norm(grad_cpu, p=2) 已经是 per-client（因为 grad_cpu 是 1D 向量）
            norm = torch.norm(grad_cpu, p=2).item()
            norms.append(norm)
            
            if norm > 1e-8:  # 避免除零
                normalized_grad = grad_cpu / norm
            else:
                # 如果范数为 0，保持原样
                normalized_grad = grad_cpu
            normalized_grads.append(normalized_grad)
        
        return normalized_grads, np.array(norms)
    
    def truncated_svd(self, data: torch.Tensor) -> torch.Tensor:
        """
        Step 6: 降维（Randomized SVD - 不去中心化）
        
        randomized_svd(n_components=100)
        
        🎯 作用：
        - 降低计算量
        - 保持数据结构
        - 内存友好，避免 GPU OOM
        - **完全绕过 scipy LU 分解**
        - **避免 PCA 的隐式去均值操作**
        
        🎯 为什么选择 Randomized SVD：
        - 不依赖 scipy.linalg.lu（避免 dtype 错误）
        - 不进行 X - mean(X)（避免方向扭曲）
        - 适合大规模高维数据
        - 效果 ≈ PCA，但更适合攻防场景
        
        ⚠️ 关键说明（论文级）：
        We adopt randomized SVD instead of PCA to avoid implicit centering,
        which could distort gradient directions under adversarial settings.
        
        Args:
            data: 输入数据 [num_clients, param_dim]
            
        Returns:
            projected_data: 降维后的数据 [num_clients, n_components]
        """
        # 1️⃣ detach + CPU + numpy + float32
        data_cpu = data.detach().cpu().numpy().astype(np.float32)
        
        # 2️⃣ Randomized SVD（关键：不去中心化）
        from sklearn.utils.extmath import randomized_svd
        n_samples = data_cpu.shape[0]
        n_comp = min(self.n_components, n_samples - 1)
        
        # ✅ 关键修复：使用 randomized_svd 而不是 PCA
        # PCA 会执行 X - mean(X)，破坏梯度方向关系
        U, S, Vt = randomized_svd(data_cpu, n_components=n_comp, random_state=42)
        
        # projection: X ≈ U * S * Vt, projection = U * S
        projected_data = U * S
        
        # 3️⃣ 移回 GPU（如果需要）
        return torch.from_numpy(projected_data).float().to(device=data.device)
    
    def compute_cosine_similarity(self, normalized_grads: torch.Tensor) -> np.ndarray:
        """
        Step 7: 计算余弦相似度矩阵
        
        sim[i,j] = cosine(g_i, g_j)
        
        🎯 检测能力：
        - Class-Poison: 与正常客户端方向偏离
        - Objn-Poison: 梯度方向整体漂移
        - BBox-Poison: 可能也异常
        
        ⚠️ 关键注意：
        - 必须使用 cosine_similarity API
        - 不能直接用 projected @ projected.T（这不是 cosine）
        - 即使输入已 L2 normalized，SVD 后长度也会改变
        
        Args:
            normalized_grads: L2 归一化后的梯度矩阵 [num_clients, dim]
            
        Returns:
            sim_matrix: 余弦相似度矩阵 [num_clients, num_clients]
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        # ✅ 关键修复：使用 cosine_similarity API
        # 不能用：sim = projected @ projected.T（这不是 cosine）
        sim_matrix = cosine_similarity(normalized_grads)
        
        return sim_matrix
    
    def process_gradients(self, global_state: Dict[str, torch.Tensor],
                         local_states: List[Dict[str, torch.Tensor]]) -> Dict:
        """
        Step 8: 完整的梯度处理流程（对外接口）
        
        整合所有步骤，输出最终结果：
        
        processed_data = {
            "backbone": {
                "norms": [...],
                "sim_matrix": [...]
            },
            "cls_head": {...},
            "reg_head": {...}
        }
        
        Args:
            global_state: 全局模型参数
            local_states: 各客户端本地模型参数列表
            
        Returns:
            processed_data: 处理后的数据，包含每个模块的 norm 和 sim_matrix
        """
        # 清理 GPU 缓存，防止 OOM
        torch.cuda.empty_cache()
        
        # Step 1: 计算梯度
        gradients = self.compute_gradients(global_state, local_states)
        
        # Step 2: 按模块拆分
        module_grads_dict = self.split_into_modules(gradients)
        
        # Step 3-7: 对每个模块进行处理（全部在 CPU 上）
        processed_data = {}
        
        for module_name, module_grads in module_grads_dict.items():
            if len(module_grads) == 0:
                continue
                
            # Step 3: 构建模块矩阵（转 CPU）
            module_matrix = self.build_module_matrix(module_grads)
            module_matrix_cpu = module_matrix.detach().cpu()
            
            # Step 4 & 5: 提取幅值特征 + L2 归一化（返回 norms 和 normalized）
            normalized_grads, norms = self.l2_normalize(module_grads)
            normalized_matrix = torch.stack(normalized_grads)  # 已经在 CPU 上
            
            # Step 6: Randomized SVD 降维（不去中心化）
            projected_data = self.truncated_svd(normalized_matrix)
            
            # Step 7: 计算余弦相似度矩阵（使用 cosine_similarity API）
            sim_matrix = self.compute_cosine_similarity(projected_data)
            
            # Step 8: 存储结果
            processed_data[module_name] = {
                'norms': norms,
                'sim_matrix': sim_matrix
            }
        
        # 最后清理一次 GPU 缓存
        torch.cuda.empty_cache()
        
        return processed_data
