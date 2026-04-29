"""
Stage 3: 动态防御触发机制

定位：根据Stage 1的输出决定是否启用防御
触发条件：
1. 攻击密度触发：异常客户端比例 > 阈值（默认0.15）
2. AP下降触发：mAP单轮下降超过阈值（默认0.02）
3. 定期轮次触发：每隔N轮触发一次（兜底机制）

决策逻辑：
- 未触发 → 使用FedAvg聚合（无干预）
- 触发 → 进入Stage 2执行防御
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque


class Stage3Trigger:
    """
    动态防御触发机制
    
    核心功能：
    1. 攻击密度检测（基于Stage 1的异常分数）
    2. AP下降检测（基于模型性能指标）
    3. 定期轮次触发（兜底机制）
    4. 多信号融合决策
    """
    
    def __init__(self,
                 attack_density_threshold: float = 0.15,
                 anomaly_score_threshold: float = 0.5,
                 ap_drop_threshold: float = 0.02,
                 ap_window_size: int = 5,
                 stage_trigger_rounds: Optional[List[Tuple[int, int]]] = None,
                 modules: List[str] = None):
        """
        初始化Stage 3触发器
        
        Args:
            attack_density_threshold: 攻击密度阈值（推荐0.15）
            anomaly_score_threshold: 异常分数阈值（默认0.5）
            ap_drop_threshold: AP下降阈值（默认0.02，即2%）
            ap_window_size: AP滑动窗口大小
            stage_trigger_rounds: 定期触发轮次配置
                例：[(1, 10, 2), (11, 30, 5), (31, None, 10)]
                表示：1-10轮每2轮触发，11-30轮每5轮触发，31+轮每10轮触发
            modules: 需要检测的模块列表
        """
        self.attack_density_threshold = attack_density_threshold
        self.anomaly_score_threshold = anomaly_score_threshold
        self.ap_drop_threshold = ap_drop_threshold
        self.ap_window_size = ap_window_size
        
        # 定期触发配置
        if stage_trigger_rounds is None:
            # 默认配置：分阶段调度
            self.stage_trigger_rounds = [
                (1, 10, 2),    # 1-10轮：每2轮触发
                (11, 30, 5),   # 11-30轮：每5轮触发
                (31, None, 10) # 31+轮：每10轮触发
            ]
        else:
            self.stage_trigger_rounds = stage_trigger_rounds
        
        self.modules = modules if modules else ['backbone', 'cls_head', 'reg_head']
        
        # AP历史记录
        self.ap_history = deque(maxlen=ap_window_size * 2)
        
        # 触发统计
        self.trigger_stats = {
            'total_rounds': 0,
            'triggered_rounds': 0,
            'trigger_reasons': {
                'attack_density': 0,
                'ap_drop': 0,
                'periodic': 0
            }
        }
    
    def check_attack_density(self, anomaly_scores: Dict[str, List[float]]) -> Tuple[bool, float, str]:
        """
        检查攻击密度是否超过阈值
        
        Args:
            anomaly_scores: Stage 1输出的异常分数
        
        Returns:
            triggered: 是否触发
            attack_density: 攻击密度值
            reason: 触发原因
        """
        if not anomaly_scores:
            return False, 0.0, ""
        
        # 计算每个客户端的最大异常分数（跨模块，最坏风险原则）
        n_clients = len(list(anomaly_scores.values())[0])
        max_scores = []
        
        for cid in range(n_clients):
            max_score = 0.0
            for module_name in self.modules:
                if module_name in anomaly_scores and cid < len(anomaly_scores[module_name]):
                    max_score = max(max_score, anomaly_scores[module_name][cid])
            max_scores.append(max_score)
        
        # 计算攻击密度：异常客户端比例
        anomaly_ratio = np.mean([s > self.anomaly_score_threshold for s in max_scores])
        
        triggered = anomaly_ratio > self.attack_density_threshold
        reason = f"攻击密度过高 ({anomaly_ratio:.2%} > {self.attack_density_threshold:.2%})" if triggered else ""
        
        return triggered, float(anomaly_ratio), reason
    
    def check_ap_drop(self, current_ap: Optional[float] = None) -> Tuple[bool, float, str]:
        """
        检查AP是否出现显著下降
        
        Args:
            current_ap: 当前轮的AP值（如果为None则仅基于历史判断）
        
        Returns:
            triggered: 是否触发
            ap_drop: AP下降值
            reason: 触发原因
        """
        if current_ap is not None:
            self.ap_history.append(current_ap)
        
        # 需要足够的历史数据
        if len(self.ap_history) < self.ap_window_size * 2:
            return False, 0.0, ""
        
        # 计算近期AP和历史AP
        ap_list = list(self.ap_history)
        recent_ap = np.mean(ap_list[-self.ap_window_size:])
        previous_ap = np.mean(ap_list[-self.ap_window_size*2:-self.ap_window_size])
        
        ap_drop = previous_ap - recent_ap
        triggered = ap_drop > self.ap_drop_threshold
        reason = f"mAP下降 {ap_drop:.4f} (> {self.ap_drop_threshold:.4f})" if triggered else ""
        
        return triggered, float(ap_drop), reason
    
    def check_periodic_trigger(self, round_num: int) -> Tuple[bool, str]:
        """
        检查是否到达定期触发轮次
        
        Args:
            round_num: 当前轮次
        
        Returns:
            triggered: 是否触发
            reason: 触发原因
        """
        for start_round, end_round, interval in self.stage_trigger_rounds:
            if end_round is None:
                # 最后一个阶段：round_num >= start_round
                if round_num >= start_round and round_num % interval == 0:
                    reason = f"第{round_num}轮定期检测（每{interval}轮）"
                    return True, reason
            else:
                # 中间阶段：start_round <= round_num <= end_round
                if start_round <= round_num <= end_round and round_num % interval == 0:
                    reason = f"第{round_num}轮定期检测（每{interval}轮）"
                    return True, reason
        
        return False, ""
    
    def should_trigger(self, 
                      anomaly_scores: Dict[str, List[float]],
                      round_num: int,
                      current_ap: Optional[float] = None) -> Tuple[bool, Dict]:
        """
        综合判断是否触发防御
        
        Args:
            anomaly_scores: Stage 1输出的异常分数
            round_num: 当前轮次
            current_ap: 当前轮的AP值（可选）
        
        Returns:
            triggered: 是否触发防御
            trigger_info: 触发信息（包含各条件的详细信息）
        """
        self.trigger_stats['total_rounds'] += 1
        
        trigger_flags = []
        trigger_details = {}
        
        # 1. 攻击密度检测
        density_triggered, attack_density, density_reason = self.check_attack_density(anomaly_scores)
        trigger_flags.append(density_triggered)
        trigger_details['attack_density'] = {
            'triggered': density_triggered,
            'value': attack_density,
            'reason': density_reason
        }
        if density_triggered:
            self.trigger_stats['trigger_reasons']['attack_density'] += 1
        
        # 2. AP下降检测
        ap_triggered, ap_drop, ap_reason = self.check_ap_drop(current_ap)
        trigger_flags.append(ap_triggered)
        trigger_details['ap_drop'] = {
            'triggered': ap_triggered,
            'value': ap_drop,
            'reason': ap_reason
        }
        if ap_triggered:
            self.trigger_stats['trigger_reasons']['ap_drop'] += 1
        
        # 3. 定期轮次检测
        periodic_triggered, periodic_reason = self.check_periodic_trigger(round_num)
        trigger_flags.append(periodic_triggered)
        trigger_details['periodic'] = {
            'triggered': periodic_triggered,
            'reason': periodic_reason
        }
        if periodic_triggered:
            self.trigger_stats['trigger_reasons']['periodic'] += 1
        
        # 综合判定：任一条件触发即执行防御
        triggered = any(trigger_flags)
        
        if triggered:
            self.trigger_stats['triggered_rounds'] += 1
        
        trigger_info = {
            'triggered': triggered,
            'round_num': round_num,
            'details': trigger_details,
            'stats': dict(self.trigger_stats)
        }
        
        return triggered, trigger_info
    
    def get_trigger_summary(self) -> Dict:
        """
        获取触发统计摘要
        
        Returns:
            summary: 触发统计摘要
        """
        total = self.trigger_stats['total_rounds']
        triggered = self.trigger_stats['triggered_rounds']
        
        summary = {
            'total_rounds': total,
            'triggered_rounds': triggered,
            'trigger_rate': triggered / total if total > 0 else 0.0,
            'trigger_reasons': dict(self.trigger_stats['trigger_reasons']),
            'ap_history_length': len(self.ap_history)
        }
        
        return summary
    
    def reset(self):
        """重置触发器状态"""
        self.ap_history.clear()
        self.trigger_stats = {
            'total_rounds': 0,
            'triggered_rounds': 0,
            'trigger_reasons': {
                'attack_density': 0,
                'ap_drop': 0,
                'periodic': 0
            }
        }