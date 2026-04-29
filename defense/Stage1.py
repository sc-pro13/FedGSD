"""
Stage 1: 空-时跨维度梯度取证检测（Cross-Dimensional Gradient Forensics, CDGF）

定位：永远执行的轻量级侦测模块（每轮训练必运行）
输入：各客户端上传的梯度（经GradientProcessor预处理）
输出：module-wise anomaly score (连续值 [0,1])
"""

import numpy as np
from scipy.special import expit  # sigmoid函数
from sklearn.utils.extmath import randomized_svd
from typing import Dict, List, Tuple, Any


class CDGFDetector:
    """
    空-时跨维度梯度取证检测器
    
    核心功能：
    1. 使用Truncated SVD提取低维特征
    2. 计算三类Z-score（幅值、空间方向、时序一致性）
    3. Sigmoid归一化输出连续异常分数
    4. 时序动量建模
    """
    
    def __init__(self, 
                 n_components: int = 100,
                 alpha: float = 0.8,
                 sigmoid_offset: float = 2.5,
                 modules: List[str] = None):
        """
        初始化CDGF检测器
        
        Args:
            n_components: SVD降维后的维度数
            alpha: 时序动量系数 (推荐0.7~0.9)
            sigmoid_offset: Sigmoid归一化偏移量
            modules: 需要检测的模块列表
        """
        self.n_components = n_components
        self.alpha = alpha
        self.sigmoid_offset = sigmoid_offset
        self.modules = modules if modules else ['backbone', 'cls_head', 'reg_head']
        
        # 历史状态存储
        self.history_momentum = {module: {} for module in self.modules}
        
        # 固定随机子采样索引（用于时序检测，避免SVD符号翻转问题）
        self.fixed_indices = {}
        
    def set_fixed_indices(self, module_dims: Dict[str, int], subsample_size: int = 5000):
        """
        设置固定随机子采样索引（用于时序检测）
        
        Args:
            module_dims: 各模块梯度维度 {module_name: dimension}
            subsample_size: 子采样大小
        """
        np.random.seed(42)  # 固定随机种子确保跨轮次一致性
        for module_name, dim in module_dims.items():
            if dim > subsample_size:
                self.fixed_indices[module_name] = np.random.choice(
                    dim, subsample_size, replace=False
                )
            else:
                self.fixed_indices[module_name] = np.arange(dim)
    
    def extract_svd_features(self, gradients: List[np.ndarray]) -> np.ndarray:
        """
        使用Truncated SVD提取低维特征（用于空间检测）
        
        Args:
            gradients: 客户端梯度列表
            
        Returns:
            features: 低维特征矩阵 [n_clients, n_components]
        """
        # 将梯度展平为矩阵
        grad_matrix = np.array([g.flatten() for g in gradients])
        
        # 如果梯度维度小于n_components，直接返回
        if grad_matrix.shape[1] <= self.n_components:
            return grad_matrix
        
        # 使用randomized_svd进行降维
        U, sigma, Vt = randomized_svd(
            grad_matrix, 
            n_components=self.n_components,
            random_state=42
        )
        
        # 返回降维后的特征
        features = U * sigma
        return features
    
    def extract_temporal_features(self, gradients: List[np.ndarray], module_name: str) -> np.ndarray:
        """
        使用固定随机子采样提取时序特征（避免SVD符号翻转问题）
        
        Args:
            gradients: 客户端梯度列表
            module_name: 模块名称
            
        Returns:
            features: 时序特征矩阵 [n_clients, subsample_size]
        """
        # 展平梯度
        grad_matrix = np.array([g.flatten() for g in gradients])
        
        # 使用固定索引进行子采样
        if module_name in self.fixed_indices:
            indices = self.fixed_indices[module_name]
            features = grad_matrix[:, indices]
        else:
            features = grad_matrix
        
        return features
    
    def update_momentum(self, module_name: str, client_id: int, current_feature: np.ndarray) -> np.ndarray:
        """
        更新客户端的历史动量（低维空间）
        
        Args:
            module_name: 模块名称
            client_id: 客户端ID
            current_feature: 当前轮次的低维特征
            
        Returns:
            updated_momentum: 更新后的动量
        """
        if client_id not in self.history_momentum[module_name]:
            # 初始化动量
            self.history_momentum[module_name][client_id] = current_feature.copy()
        else:
            # EMA更新公式
            self.history_momentum[module_name][client_id] = (
                self.alpha * self.history_momentum[module_name][client_id] + 
                (1 - self.alpha) * current_feature
            )
        
        return self.history_momentum[module_name][client_id]
    
    def compute_norm_zscore(self, gradients: List[np.ndarray]) -> np.ndarray:
        """
        计算幅值异常Z-score
        
        Args:
            gradients: 客户端梯度列表
            
        Returns:
            z_norm: 幅值Z-score
        """
        # 计算梯度范数
        norms = np.array([np.linalg.norm(g) for g in gradients])
        
        # 计算中位数和MAD
        median_norm = np.median(norms)
        mad_norm = np.median(np.abs(norms - median_norm))
        mad_norm = mad_norm if mad_norm > 1e-6 else 1e-6
        
        # 计算Z-score
        z_norm = 0.6745 * (norms - median_norm) / mad_norm
        
        return z_norm
    
    def compute_cosine_zscore(self, features: np.ndarray) -> np.ndarray:
        """
        计算空间方向异常Z-score（基于余弦相似度）
        
        Args:
            features: 低维特征矩阵
            
        Returns:
            z_cos_space: 空间方向Z-score（已翻转符号，高值为异常）
        """
        n_clients = features.shape[0]
        
        # 计算每个客户端与其他客户端的平均余弦相似度
        mean_similarities = np.zeros(n_clients)
        
        for i in range(n_clients):
            similarities = []
            for j in range(n_clients):
                if i != j:
                    # 计算余弦相似度
                    cos_sim = np.dot(features[i], features[j]) / (
                        np.linalg.norm(features[i]) * np.linalg.norm(features[j]) + 1e-8
                    )
                    similarities.append(cos_sim)
            mean_similarities[i] = np.mean(similarities) if similarities else 0.0
        
        # 计算中位数和MAD
        median_sim = np.median(mean_similarities)
        mad_sim = np.median(np.abs(mean_similarities - median_sim))
        mad_sim = mad_sim if mad_sim > 1e-6 else 1e-6
        
        # 计算Z-score（低值为异常，需要翻转符号）
        z_cos_space = 0.6745 * (mean_similarities - median_sim) / mad_sim
        z_cos_space = -z_cos_space  # 翻转符号，使高值为异常
        
        return z_cos_space
    
    def compute_temporal_zscore(self, current_features: np.ndarray, module_name: str) -> np.ndarray:
        """
        计算时序一致性异常Z-score
        
        Args:
            current_features: 当前轮次的低维特征
            module_name: 模块名称
            
        Returns:
            z_cos_time: 时序一致性Z-score
        """
        n_clients = current_features.shape[0]
        temporal_scores = np.zeros(n_clients)
        
        for i in range(n_clients):
            if i in self.history_momentum[module_name]:
                # 计算当前特征与历史动量的余弦相似度
                history = self.history_momentum[module_name][i]
                cos_sim = np.dot(current_features[i], history) / (
                    np.linalg.norm(current_features[i]) * np.linalg.norm(history) + 1e-8
                )
                temporal_scores[i] = cos_sim
            else:
                # 如果没有历史记录，设为中性值
                temporal_scores[i] = 0.0
        
        # 计算中位数和MAD
        median_score = np.median(temporal_scores)
        mad_score = np.median(np.abs(temporal_scores - median_score))
        mad_score = mad_score if mad_score > 1e-6 else 1e-6
        
        # 计算Z-score（低值为异常，需要翻转符号）
        # 余弦相似度高=正常，低=异常，所以翻转符号使高值为异常
        z_cos_time = 0.6745 * (temporal_scores - median_score) / mad_score
        z_cos_time = -z_cos_time  # 翻转符号，使高值为异常
        
        return z_cos_time
    
    def detect(self, round_gradients: Dict[str, List[np.ndarray]], round_num: int = 0) -> Tuple[Dict[str, List[float]], Dict[str, Dict[int, np.ndarray]]]:
        """
        执行CDGF检测
        
        Args:
            round_gradients: 本轮各模块的梯度
                {
                    'backbone': [grad1, grad2, ...],
                    'cls_head': [...],
                    'reg_head': [...]
                }
            round_num: 当前轮次
                
        Returns:
            anomaly_scores: 异常分数
                {
                    'backbone': [0.1, 0.2, 0.95, ...],
                    'cls_head': [...],
                    'reg_head': [...]
                }
            updated_history: 更新后的历史状态
        """
        anomaly_scores = {}
        
        for module_name in self.modules:
            if module_name not in round_gradients:
                continue
                
            gradients = round_gradients[module_name]
            
            if len(gradients) == 0:
                anomaly_scores[module_name] = []
                continue
            
            # Step 1: 提取SVD特征（用于空间检测）
            svd_features = self.extract_svd_features(gradients)
            
            # Step 2: 提取时序特征（使用固定随机子采样）
            temporal_features = self.extract_temporal_features(gradients, module_name)
            
            # Step 3: 更新历史动量（使用SVD特征）
            for cid in range(len(gradients)):
                self.update_momentum(module_name, cid, svd_features[cid])
            
            # Step 4: 计算三类Z-score
            z_norm = self.compute_norm_zscore(gradients)  # 幅值异常
            z_cos_space = self.compute_cosine_zscore(svd_features)  # 空间方向异常
            z_cos_time = self.compute_temporal_zscore(svd_features, module_name)  # 时序一致性异常
            
            # Step 5: Sigmoid归一化
            score_norm = expit(z_norm - self.sigmoid_offset)
            score_space = expit(z_cos_space - self.sigmoid_offset)
            score_time = expit(z_cos_time - self.sigmoid_offset)
            
            # Step 6: 最坏风险原则融合（取最大值）
            A_module = np.maximum.reduce([score_norm, score_space, score_time])
            anomaly_scores[module_name] = A_module.tolist()
        
        return anomaly_scores, self.history_momentum
    
    def reset(self):
        """重置检测器状态"""
        self.history_momentum = {module: {} for module in self.modules}
        self.fixed_indices = {}