"""
Stage 2: 模块级信任权重聚合与防御执行

定位：仅在触发时执行的核心防御模块
核心创新：module-wise trust control（模块级信任控制）

三大步骤：
1. 模块级信任更新（连续控制）
2. 隔离机制（模块级剔除）
3. 模块级加权聚合（差异化处理）
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


class Stage2Defender:
    """
    模块级信任权重聚合与防御执行器
    
    核心功能：
    1. 基于Stage 1的异常分数计算模块级信任权重
    2. 实现隔离机制（信任值低于阈值的客户端在该模块被剔除）
    3. 执行模块级加权聚合（同一客户端在不同模块可有不同权重）
    """
    
    def __init__(self,
                 eta: float = 2.0,
                 trust_threshold: float = 0.1,
                 trust_lower_bound: float = 0.05,
                 modules: List[str] = None,
                 use_ema: bool = False,
                 ema_beta: float = 0.5):
        """
        初始化Stage 2防御器
        
        Args:
            eta: 惩罚强度（推荐2.0~3.0）
            trust_threshold: 隔离阈值（低于此值则在该模块剔除）
            trust_lower_bound: 信任值下界（防止完全抛弃）
            modules: 需要防御的模块列表
            use_ema: 是否使用EMA恢复机制（默认False，推荐无记忆模式）
            ema_beta: EMA平滑系数（仅当use_ema=True时有效，推荐0.5）
        """
        self.eta = eta
        self.trust_threshold = trust_threshold
        self.trust_lower_bound = trust_lower_bound
        self.modules = modules if modules else ['backbone', 'cls_head', 'reg_head']
        self.use_ema = use_ema
        self.ema_beta = ema_beta
        
        # 信任历史记录 {module: {cid: trust_value}}
        self.trust_history = {
            module: {} for module in self.modules
        }
        
        # 统计信息
        self.defense_stats = {
            'total_rounds': 0,
            'defense_rounds': 0,
            'isolated_clients': {module: [] for module in self.modules}
        }
    
    def update_trust(self, anomaly_scores: Dict[str, List[float]]) -> Dict[str, Dict[int, float]]:
        """
        更新模块级信任权重
        
        Args:
            anomaly_scores: Stage 1输出的异常分数
                {
                    'backbone': [0.1, 0.2, 0.95, ...],
                    'cls_head': [...],
                    'reg_head': [...]
                }
        
        Returns:
            trust_history: 更新后的信任权重
                {
                    'backbone': {0: 0.82, 1: 0.85, 2: 0.15, ...},
                    'cls_head': {...},
                    'reg_head': {...}
                }
        """
        self.defense_stats['defense_rounds'] += 1
        
        for module_name in self.modules:
            if module_name not in anomaly_scores:
                continue
            
            scores = anomaly_scores[module_name]
            
            for cid, score in enumerate(scores):
                if self.use_ema:
                    # 方案B：EMA恢复机制（适合长期稳定FL环境）
                    old_trust = self.trust_history[module_name].get(cid, 1.0)
                    new_trust = (
                        self.ema_beta * old_trust +
                        (1 - self.ema_beta) * np.exp(-self.eta * score)
                    )
                else:
                    # 方案A：无记忆本轮直出（推荐，数值稳定性最好）
                    # 因为anomaly_score已包含时序信息，不需要累乘历史
                    new_trust = np.exp(-self.eta * score)
                
                # 强制下界（防止完全抛弃）
                self.trust_history[module_name][cid] = max(new_trust, self.trust_lower_bound)
        
        return self.trust_history
    
    def apply_isolation(self) -> Dict[str, Dict[int, float]]:
        """
        应用隔离机制：将信任值低于阈值的客户端在该模块剔除
        
        Returns:
            trust_history: 应用隔离后的信任权重
        """
        isolated_count = {module: 0 for module in self.modules}
        
        for module_name in self.modules:
            isolated_clients = []
            
            for cid in list(self.trust_history[module_name].keys()):
                if self.trust_history[module_name][cid] < self.trust_threshold:
                    # 模块级剔除
                    self.trust_history[module_name][cid] = 0.0
                    isolated_clients.append(cid)
                    isolated_count[module_name] += 1
            
            self.defense_stats['isolated_clients'][module_name] = isolated_clients
        
        return self.trust_history
    
    def aggregate(self, local_gradients: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        """
        模块级加权聚合（核心创新：差异化处理）
        
        同一个恶意客户端可以实现模块级差异化处理：
        - backbone: ✅ 保留（正常贡献）
        - cls_head: ✅ 保留（正常贡献）
        - reg_head: ❌ 剔除（检测到BBox-Poison攻击）
        
        Args:
            local_gradients: 每个客户端的梯度字典列表
                [
                    {'backbone': grad, 'cls_head': grad, 'reg_head': grad},  # client 0
                    {'backbone': grad, 'cls_head': grad, 'reg_head': grad},  # client 1
                    ...
                ]
        
        Returns:
            global_gradients: 聚合后的全局梯度
                {
                    'backbone': aggregated_grad,
                    'cls_head': aggregated_grad,
                    'reg_head': aggregated_grad
                }
        """
        self.defense_stats['total_rounds'] += 1
        global_gradients = {}
        
        for module_name in self.modules:
            weighted_sum = None
            total_weight = 0.0
            valid_clients = 0
            
            for cid, local_grad in enumerate(local_gradients):
                # 获取该客户端在该模块的信任值
                weight = self.trust_history[module_name].get(cid, 1.0)
                
                # 只聚合信任值 > 0 的客户端（隔离机制已将被隔离的设为0）
                if weight > 0:
                    if module_name in local_grad:
                        grad = local_grad[module_name]
                        
                        if weighted_sum is None:
                            weighted_sum = weight * grad
                        else:
                            weighted_sum += weight * grad
                        
                        total_weight += weight
                        valid_clients += 1
            
            # 归一化
            if total_weight > 0:
                global_gradients[module_name] = weighted_sum / total_weight
            else:
                # 安全回退：如果所有客户端都被隔离，使用算术平均
                print(f"⚠️ 警告：{module_name} 总权重为0（{valid_clients}个有效客户端），使用算术平均")
                grads = [lg[module_name] for lg in local_gradients if module_name in lg]
                if len(grads) > 0:
                    global_gradients[module_name] = np.mean(grads, axis=0)
                else:
                    # 极端情况：没有任何客户端有该模块的梯度
                    global_gradients[module_name] = None
        
        return global_gradients
    
    def defend(self, 
               anomaly_scores: Dict[str, List[float]],
               local_gradients: List[Dict[str, np.ndarray]]) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[int, float]], Dict]:
        """
        执行完整的Stage 2防御流程
        
        Args:
            anomaly_scores: Stage 1输出的异常分数
            local_gradients: 每个客户端的梯度字典
        
        Returns:
            global_gradients: 聚合后的全局梯度
            trust_history: 当前轮的信任权重
            defense_info: 防御信息（用于日志和监控）
        """
        # Step 1: 更新信任权重
        self.update_trust(anomaly_scores)
        
        # Step 2: 应用隔离机制
        self.apply_isolation()
        
        # Step 3: 模块级加权聚合
        global_gradients = self.aggregate(local_gradients)
        
        # 收集防御信息
        defense_info = {
            'trust_history': {
                module: dict(trusts) for module, trusts in self.trust_history.items()
            },
            'isolated_clients': dict(self.defense_stats['isolated_clients']),
            'stats': dict(self.defense_stats)
        }
        
        return global_gradients, self.trust_history, defense_info
    
    def get_trust_report(self) -> Dict:
        """
        生成信任报告（用于日志和可视化）
        
        Returns:
            report: 信任报告
        """
        report = {
            'modules': {},
            'stats': dict(self.defense_stats)
        }
        
        for module_name in self.modules:
            trusts = self.trust_history[module_name]
            if len(trusts) > 0:
                trust_values = list(trusts.values())
                report['modules'][module_name] = {
                    'mean_trust': np.mean(trust_values),
                    'min_trust': np.min(trust_values),
                    'max_trust': np.max(trust_values),
                    'isolated_count': len(self.defense_stats['isolated_clients'][module_name]),
                    'total_clients': len(trusts)
                }
        
        return report
    
    def reset(self):
        """重置防御器状态"""
        self.trust_history = {module: {} for module in self.modules}
        self.defense_stats = {
            'total_rounds': 0,
            'defense_rounds': 0,
            'isolated_clients': {module: [] for module in self.modules}
        }
    
    def initialize_trust(self, n_clients: int, initial_trust: float = 1.0):
        """
        初始化所有客户端的信任值
        
        Args:
            n_clients: 客户端数量
            initial_trust: 初始信任值（默认1.0）
        """
        for module_name in self.modules:
            for cid in range(n_clients):
                self.trust_history[module_name][cid] = initial_trust