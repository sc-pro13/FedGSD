from data.dataset import VOC_BBOX_LABEL_NAMES, INRIA_BBOX_LABEL_NAMES
from utils.io_tool import create_output_dir
from utils.eval_tool import eval
from fl.dataset_generator import FederatedDatasetGenerator
from fl.client import FederatedClient
from fl.server import FederatedServer
from defense.Stage1 import CDGFDetector
from defense.Stage2 import Stage2Defender
from defense.Stage3 import Stage3Trigger
from tqdm import tqdm
import torch
import numpy as np
import argparse
import pickle
import copy
import time
import os


########################################################################################################################
#                                    Hyperparameters for Federated Object Detection                                    #
########################################################################################################################
parser = argparse.ArgumentParser()

# Simulation parameters
parser.add_argument('--gpu_id', type=int, default=0)
parser.add_argument('--random_seed', type=int, default=2021)
parser.add_argument('--benign', action="store_true", default=False)
parser.add_argument('--dataset', type=str, default='voc', choices=['voc', 'inria'])
parser.add_argument('--num_clients', type=int, default=100)
parser.add_argument('--num_rounds', type=int, default=200)
parser.add_argument('--num_test_imgs', type=int, default=1000)

# Server-Client
parser.add_argument('--frac_participants', type=float, default=0.10)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--optimizer', type=str, default='sgd', choices=['sgd', 'momentum'])
parser.add_argument('--local_epochs', type=int, default=1)
parser.add_argument('--load_path', type=str, default=None)

# Poisoning parameters
parser.add_argument('--poison', type=str, default='class', choices=['class', 'bbox', 'objn'])
parser.add_argument('--frac_malicious', type=float, default=0.20)
parser.add_argument('--source_class', type=str, default='person', choices=VOC_BBOX_LABEL_NAMES)
parser.add_argument('--bbox_shrinkage', type=float, default=0.10)  # bbox poison
parser.add_argument('--target_class', type=str, default='pottedplant', choices=VOC_BBOX_LABEL_NAMES)  # class poison
parser.add_argument('--alpha', type=float, default=0.30)

# Defense parameters (Stage 1/2/3)
parser.add_argument('--enable_defense', action='store_true', default=False, 
                    help='启用三阶段防御系统')
parser.add_argument('--defense_svd_dim', type=int, default=100, 
                    help='Stage 1: SVD降维维度，保留主要特征成分(推荐50-200)')
parser.add_argument('--defense_momentum_alpha', type=float, default=0.8, 
                    help='Stage 1: 时序动量系数，控制历史信息保留比例(推荐0.7-0.9)')
parser.add_argument('--defense_eta', type=float, default=2.0, 
                    help='Stage 2: 惩罚强度，控制信任值下降速度(推荐1.5-3.0)')
parser.add_argument('--defense_trust_threshold', type=float, default=0.1, 
                    help='Stage 2: 隔离阈值，低于此值的客户端在该模块被剔除')
parser.add_argument('--defense_attack_density_threshold', type=float, default=0.15, 
                    help='Stage 3: 攻击密度阈值，异常客户端比例超过此值触发防御')
parser.add_argument('--defense_ap_drop_threshold', type=float, default=0.02, 
                    help='Stage 3: AP下降阈值，mAP下降超过此值触发防御(默认2%)')

# I/O and Logging
parser.add_argument('--root_dir_voc', type=str, default='./datasets/VOCdevkit/VOC2007')
parser.add_argument('--root_dir_inria', type=str, default='./datasets/INRIAdevkit/INRIAPerson')
parser.add_argument('--root_dir_output', type=str, default='./outputs/') 

config = parser.parse_args()

########################################################################################################################
os.environ['CUDA_VISIBLE_DEVICES'] = str(config.gpu_id)

output_folder = create_output_dir(config)
print('Output folder: %s' % output_folder)

# CSV 日志文件头（首次创建时写入）
csv_header = 'round,time,loss,malicious_clients,participant_indices,mAP,AP_all_classes,AP_source,TP,FP,FN,TN,Precision,Recall,defense_triggered,attack_density,trust_backbone,trust_cls,trust_reg\n'
csv_path = os.path.join(output_folder, 'log.csv')
if not os.path.exists(csv_path):
    with open(csv_path, 'w') as o:
        o.write(csv_header)


if __name__ == '__main__':
    ####################################################################################################################
    # Dataset Preparation
    ####################################################################################################################
    test_dataloader, train_dataloaders = FederatedDatasetGenerator.prepare(config)

    benign_client_indices, malicious_client_indices = FederatedDatasetGenerator.setup_malicious_clients(config, train_dataloaders)
    print('Benign Clients    (%d): %s' % (len(benign_client_indices), str(benign_client_indices)))
    print('Malicious Clients (%d): %s' % (len(malicious_client_indices), str(malicious_client_indices)))

    ####################################################################################################################
    # Model Construction
    ####################################################################################################################
    print('Constructing the federated server...')
    server = FederatedServer(config, benign_client_indices, malicious_client_indices)
    print('Constructing the simulated federated clients...')
    client = FederatedClient(config)
    
    ####################################################################################################################
    # Defense System Initialization (Stage 1/2/3)
    ####################################################################################################################
    # Always initialize Stage 1 for monitoring (even if defense is not enabled)
    stage1 = CDGFDetector(
        n_components=config.defense_svd_dim,
        alpha=config.defense_momentum_alpha,
        sigmoid_offset=2.5
    )
    
    if config.enable_defense:
        print('\n' + '='*70)
        print('Initializing Three-Stage Defense System')
        print('='*70)
        
        print(f'✓ Stage 1: CDGF Detector (SVD dim={config.defense_svd_dim}, alpha={config.defense_momentum_alpha})')
        
        # Stage 2: Defender
        stage2 = Stage2Defender(
            eta=config.defense_eta,
            trust_threshold=config.defense_trust_threshold,
            trust_lower_bound=0.05,
            use_ema=False  # 使用无记忆模式（推荐）
        )
        print(f'✓ Stage 2: Module-wise Defender (eta={config.defense_eta}, threshold={config.defense_trust_threshold})')
        
        # Stage 3: Trigger
        stage3 = Stage3Trigger(
            attack_density_threshold=config.defense_attack_density_threshold,
            ap_drop_threshold=config.defense_ap_drop_threshold
        )
        print(f'✓ Stage 3: Dynamic Trigger (density={config.defense_attack_density_threshold}, ap_drop={config.defense_ap_drop_threshold})')
        print('='*70 + '\n')
    else:
        stage2 = None
        stage3 = None
        print('\n⚠️  Defense system DISABLED (Stage 1 monitoring only, use --enable_defense to activate full defense)\n')

    ####################################################################################################################
    # Federated Learning
    ####################################################################################################################
    for r in range(config.num_rounds):
        start_time = time.time()

        # Select random clients
        participant_indices = server.get_participant_indices()
        benign_participant_indices = participant_indices.difference(malicious_client_indices)
        malicious_participant_indices = participant_indices.intersection(malicious_client_indices)
        print('Benign    Participants (%d): %s' % (len(benign_participant_indices), benign_participant_indices))
        print('Malicious Participants (%d): %s' % (len(malicious_participant_indices), malicious_participant_indices))

        loss = []
        for client_id in tqdm(participant_indices):
            is_malicious = (client_id in malicious_client_indices)

            ############################################################################################################
            # 1) Get the latest weights from the global model
            _state_dict = copy.deepcopy(server.global_model.state_dict())
            client.load(_state_dict)

            # 2) Run training
            local_loss, local_state_dict, local_n_k = client.update(dataloader=train_dataloaders[client_id],
                                                                    num_epochs=server.num_epochs, lr=server.lr)

            # 3) Send the local model to the server
            server.receive(local_state_dict=local_state_dict, n_k=local_n_k)
            ############################################################################################################
            loss.append(local_loss)
        loss = float(np.mean(loss))

        # ⭐ 清理 GPU 缓存，防止 OOM
        torch.cuda.empty_cache()
        
        # ⭐ 关键修复：在 aggregate 之前保存 buffer 副本（因为 aggregate 会清空 buffer）
        local_states = copy.deepcopy(server._local_states_buffer)
        
        # DEBUG: 验证 buffer 是否正确保存
        if r == 0:
            print(f"\n[DEBUG] Buffer size before aggregate: {len(local_states)}")
            if len(local_states) > 0:
                print(f"[DEBUG] Buffer sample type: {type(local_states[0])}")
                print(f"[DEBUG] Buffer contains tuple: {isinstance(local_states[0], tuple)}")
            print()
        
        # Server aggregate
        with torch.no_grad():  # ⭐ 禁用梯度计算，节省内存
            processed_data = server.aggregate()
        end_time = time.time()
        
        # ========== Three-Stage Defense System ==========
        defense_triggered = False
        attack_density = 0.0
        trust_backbone = 1.0
        trust_cls = 1.0
        trust_reg = 1.0
        anomaly_scores = {}
        round_gradients = None
        
        # 使用之前保存的 buffer 副本（已经在 aggregate 之前保存）
        if config.enable_defense:
            # 即使为空，也初始化结构
            anomaly_scores = {m: [] for m in ['backbone', 'cls_head', 'reg_head']}
            
            if len(local_states) > 0 and len(participant_indices) > 0:
                # ⭐ 在 no_grad 环境下提取梯度，节省内存
                with torch.no_grad():
                    round_gradients = extract_gradients_from_states(
                        local_states,
                        server.global_model.state_dict(),
                        sorted(list(participant_indices))
                    )
                
                # 检查 round_gradients 是否有效
                valid_input = (
                    round_gradients is not None and
                    any(len(v) > 0 for v in round_gradients.values())
                )
                
                # DEBUG: 打印梯度统计信息（可选，验证问题）
                if r == 0:  # 只在第一轮打印
                    print(f"\n[DEBUG] round_gradients 统计:")
                    for k, v in round_gradients.items():
                        print(f"   {k}: {len(v)} clients")
                    print()
                
                if valid_input:
                    anomaly_scores, _ = stage1.detect(round_gradients, round_num=r+1)
                else:
                    # 如果输入为空，保持空结构
                    anomaly_scores = {m: [] for m in ['backbone', 'cls_head', 'reg_head']}
                    if r == 0:  # 只在第一轮打印警告
                        print(f"\n⚠️  Warning: round_gradients is empty, Stage1 will output empty scores\n")
            
            # ==============================
            # ⭐ 强制每一轮都打印（核心修改）
            # ==============================
            print(f'\n异常分数 (Round {r+1}):')
            
            client_ids = sorted(list(participant_indices))
            
            for module_name in ['backbone', 'cls_head', 'reg_head']:
                scores = anomaly_scores.get(module_name, [])
                
                if len(scores) == 0:
                    print(f'   {module_name}异常分数: []')
                    continue
                
                # 修复：用真实 client_id，而不是 enumerate
                score_str = ', '.join([
                    f'{client_ids[i]}:{scores[i]:.4f}'
                    for i in range(min(len(scores), len(client_ids)))
                ])
                
                print(f'   {module_name}异常分数: [{score_str}]')
            
            print()
        
        # Stage 2/3: Only run when defense is enabled
        if config.enable_defense:
            # Stage 3: Trigger Decision
            if stage3 is not None:
                triggered, trigger_info = stage3.should_trigger(
                    anomaly_scores,
                    round_num=r+1,
                    current_ap=None
                )
                
                attack_density = trigger_info['details']['attack_density']['value']
                
                # 防止 NaN
                if np.isnan(attack_density):
                    attack_density = 0.0
                
                if triggered and stage2 is not None:
                    defense_triggered = True
                    print(f'\n Defense TRIGGERED (Round {r+1})')
                    print(f'   Attack Density: {attack_density:.2%}')
                    
                    # Stage 2: Module-wise Defense Execution
                    local_gradients_for_stage2 = convert_gradients_to_stage2_format(
                        round_gradients, 
                        sorted(list(participant_indices))
                    )
                    
                    global_gradients, trust_history, defense_info = stage2.defend(
                        anomaly_scores,
                        local_gradients_for_stage2
                    )
                    
                    # Update trust statistics
                    for module_name in stage2.modules:
                        trusts = [trust_history[module_name].get(cid, 1.0) for cid in range(config.num_clients) if cid in participant_indices]
                        if len(trusts) > 0:
                            avg_trust = np.mean(trusts)
                            if module_name == 'backbone':
                                trust_backbone = avg_trust
                            elif module_name == 'cls_head':
                                trust_cls = avg_trust
                            elif module_name == 'reg_head':
                                trust_reg = avg_trust
                    
                    print(f'   Trust: backbone={trust_backbone:.3f}, cls={trust_cls:.3f}, reg={trust_reg:.3f}')
                    print(f'✅ Defense applied\n')
                else:
                    if stage3 is not None:
                        print(f'✅ No defense needed (Round {r+1}, density={attack_density:.2%})')

        # Print and log learning process
        console_output = '[Round %d / %d] Loss: %.4f' % (r + 1, config.num_rounds, loss)
        
        # Log gradient processing info (optional, for debugging)
        if processed_data is not None:
            pass  # Silent mode to reduce output noise

        # Evaluate global model
        eval_detection, eval_result = eval(test_dataloader, server.global_model, test_num_imgs=config.num_test_imgs)
        
        mAP = eval_result['map']
        source_class_id = INRIA_BBOX_LABEL_NAMES.index(config.source_class) if config.dataset == 'inria' else VOC_BBOX_LABEL_NAMES.index(config.source_class)
        AP_source = eval_result['ap'][source_class_id]
        
        # 获取 TP, FP, FN, TN, Precision, Recall
        tp_source = eval_result['tp'].get(source_class_id, 0)
        fp_source = eval_result['fp'].get(source_class_id, 0)
        fn_source = eval_result['fn'].get(source_class_id, 0)
        tn_source = eval_result['tn'].get(source_class_id, 0)
        precision_source = eval_result['precision'].get(source_class_id, 0.0)
        recall_source = eval_result['recall'].get(source_class_id, 0.0)
        
        console_output += ' | mAP: %.2f%% | AP_{%s}: %.2f%%' % (mAP * 100, config.source_class, AP_source * 100)
        console_output += ' | TP=%d, FP=%d, FN=%d, TN=%d' % (tp_source, fp_source, fn_source, tn_source)
        console_output += ' | Precision=%.4f, Recall=%.4f' % (precision_source, recall_source)
        
        if config.enable_defense:
            console_output += ' | Defense=%s' % ('YES' if defense_triggered else 'NO')
        
        # 1. Save ckpt (optional)
        if (r + 1) % 100 == 0:
            saved_path = client.save_ckpt(output_folder=output_folder, model=server.global_model, round=r, map=mAP * 100)
            console_output += ' | Saved: %s' % saved_path
        # 2. Save eval (every round)
        with open(os.path.join(output_folder, 'eval', '%d.pkl' % r), 'wb') as o:
            pickle.dump({'detection': eval_detection, 'result': eval_result}, o)
        # 3. Save log (every round)
        with open(os.path.join(output_folder, 'log.csv'), 'a') as o:
            line = '%d,%f,%f,%s,%s,%f,%s,%.4f,%d,%d,%d,%d,%.4f,%.4f,%s,%.4f,%.4f,%.4f,%.4f\n' % (
                r, 
                end_time - start_time, 
                loss,
                '_'.join(map(str, malicious_client_indices)),
                '_'.join(map(str, participant_indices)), 
                mAP,
                '_'.join(map(str, list(eval_result['ap']))),
                AP_source,
                tp_source,
                fp_source,
                fn_source,
                tn_source,
                precision_source,
                recall_source,
                '1' if defense_triggered else '0',
                attack_density,
                trust_backbone,
                trust_cls,
                trust_reg
            )
            o.write(line)
        print(console_output)


########################################################################################################################
#                                    Helper Functions for Defense System                                                #
########################################################################################################################

def extract_gradients_from_states(local_states, global_state_dict, client_indices):
    """
    从本地状态字典中提取梯度（与全局模型的差异）
    
    Args:
        local_states: [(state_dict, n_k), ...] 本地模型权重
        global_state_dict: 全局模型权重
        client_indices: 客户端ID列表
    
    Returns:
        round_gradients: {module_name: [gradient_array, ...]}
    """
    # 初始化模块梯度字典
    round_gradients = {
        'backbone': [],
        'cls_head': [],
        'reg_head': []
    }
    
    for idx, (local_state, n_k) in enumerate(local_states):
        client_id = client_indices[idx] if idx < len(client_indices) else idx
        
        # 计算梯度（本地权重 - 全局权重）
        gradients = {}
        for key in local_state.keys():
            if isinstance(local_state[key], dict):
                continue
            # ⭐ 关键修复：强制 CPU offload + detach，避免 GPU OOM
            grad = local_state[key].detach().cpu().numpy() - global_state_dict[key].detach().cpu().numpy()
            gradients[key] = grad.flatten()
        
        # 按模块分类（简化版：根据key名称分类）
        backbone_grads = []
        cls_grads = []
        reg_grads = []
        
        for key, grad in gradients.items():
            key_lower = key.lower()
            
            # 使用与 GradientProcessor 一致的分类规则
            if any(x in key_lower for x in ['extractor', 'conv', 'vgg', 'backbone', 'features', 'layer1', 'layer2', 'layer3', 'layer4', 'base']):
                backbone_grads.append(grad)
            elif any(x in key_lower for x in ['score', 'cls', 'classifier']):
                cls_grads.append(grad)
            elif any(x in key_lower for x in ['loc', 'bbox', 'reg', 'rpn']):
                reg_grads.append(grad)
            else:
                # 默认归入 backbone（与 GradientProcessor 一致）
                backbone_grads.append(grad)
        
        # 连接每个模块的梯度
        if len(backbone_grads) > 0:
            round_gradients['backbone'].append(np.concatenate(backbone_grads))
        if len(cls_grads) > 0:
            round_gradients['cls_head'].append(np.concatenate(cls_grads))
        if len(reg_grads) > 0:
            round_gradients['reg_head'].append(np.concatenate(reg_grads))
    
    return round_gradients


def convert_gradients_to_stage2_format(round_gradients, client_indices):
    """
    将梯度转换为Stage 2需要的格式
    
    Args:
        round_gradients: {module: [grad_array, ...]}
        client_indices: 客户端ID列表
    
    Returns:
        local_gradients: [{module: grad}, ...]
    """
    n_clients = len(client_indices)
    local_gradients = []
    
    for idx in range(n_clients):
        client_grad = {}
        for module_name in ['backbone', 'cls_head', 'reg_head']:
            if module_name in round_gradients and idx < len(round_gradients[module_name]):
                client_grad[module_name] = round_gradients[module_name][idx]
        local_gradients.append(client_grad)
    
    return local_gradients
