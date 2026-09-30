import os
import json
import random
import argparse
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler

import dgl
import scipy.sparse as sp

from model import Model, RoutingGate
from utils import load_mat, preprocess_features, adj_to_dgl_graph, normalize_adj, generate_rwr_subgraph
from aug import redundancy_pruning, neighbor_completion, drop_node_features

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def parse_args():
    parser = argparse.ArgumentParser(description='Routing-Aware Graph Anomaly Detection')

    parser.add_argument('--dataset', type=str, default='cora')
    parser.add_argument('--data_dir', type=str, default='./Data', help='Dataset directory')
    parser.add_argument('--exp_name', type=str, default='full_model', help='Experiment name')
    parser.add_argument('--save_root', type=str, default='.')
    parser.add_argument('--is_ablation', action='store_true')
    parser.add_argument('--is_sensitivity', action='store_true')
    parser.add_argument('--disable_structural_refinement', action='store_true')
    parser.add_argument('--json_only', action='store_true')
    parser.add_argument('--json_result_root', type=str, default='final_json_results')

    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--embedding_dim', type=int, default=64)
    parser.add_argument('--train_epoch', type=int, default=None,
                        help='Training epochs; default 200 for Cora/CiteSeer, 100 for other datasets')
    parser.add_argument('--test_rounds', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=300)
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--fast_cuda', action='store_true')
    parser.add_argument('--amp', action='store_true')

    parser.add_argument('--subgraph_size', type=int, default=4)
    parser.add_argument('--readout', type=str, default='avg')
    parser.add_argument('--neg_sam_rat', type=int, default=1)
    parser.add_argument('--drop_prob', type=float, default=0.0)
    parser.add_argument('--weight_decay', type=float, default=0.0)

    parser.add_argument('--threshold', type=int, default=8)
    parser.add_argument('--routing_mode', type=str, default='full',
                        choices=['feat_only', 'feat_ano', 'feat_routing', 'full'])
    parser.add_argument('--routing_fusion', type=str, default='weighted',
                        choices=['multiply', 'weighted'])
    parser.add_argument('--beta_feat', type=float, default=0.6)
    parser.add_argument('--beta_ano', type=float, default=0.2)
    parser.add_argument('--beta_route', type=float, default=0.2)
    parser.add_argument('--train_stage', type=str, default='staged',
                        choices=['pruning_only', 'completion_only', 'staged'])
    parser.add_argument('--deterministic_stage', action='store_true')
    parser.add_argument('--deterministic_stage_mode', type=str, default='standard',
                        choices=['standard', 'completion_dominant'])
    parser.add_argument('--routing_warmup', type=int, default=20)
    parser.add_argument('--ema_momentum', type=float, default=0.9)
    parser.add_argument('--curriculum_power', type=float, default=1.0)

    parser.add_argument('--alpha', type=float, default=0.2)
    parser.add_argument('--tau', type=float, default=0.07)
    parser.add_argument('--lambda_intra', type=float, default=1.0)
    parser.add_argument('--lambda_inter', type=float, default=1.0)
    parser.add_argument('--lambda_gate', type=float, default=0.05)
    parser.add_argument('--lambda_decouple', type=float, default=0.05)
    parser.add_argument('--decouple_margin', type=float, default=1.0)
    parser.add_argument('--conf_low_q', type=float, default=0.30)
    parser.add_argument('--conf_high_q', type=float, default=0.70)
    parser.add_argument('--lambda_proto', type=float, default=0.02)
    parser.add_argument('--lambda_boundary', type=float, default=0.02)
    parser.add_argument('--proto_momentum', type=float, default=0.95)
    parser.add_argument('--conf_loss_warmup', type=int, default=40)
    parser.add_argument('--conf_loss_scale', type=float, default=0.2)

    args = parser.parse_args()
    if args.train_epoch is None:
        args.train_epoch = 200 if args.dataset.lower() in ('cora', 'citeseer') else 100
    return args


def set_seed(seed, deterministic=True):
    dgl.random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['OMP_NUM_THREADS'] = '1'

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = (not deterministic)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def select_augmentation_stage(epoch, total_epochs, stage_mode, curriculum_power):
    if stage_mode == 'pruning_only':
        return True
    elif stage_mode == 'completion_only':
        return False
    else:
        completion_ratio = ((epoch + 1) / float(total_epochs)) ** curriculum_power
        return random.random() > completion_ratio


def select_deterministic_stage(epoch, total_epochs, stage_mode, deterministic_stage_mode='standard'):
    if stage_mode == 'pruning_only':
        return 'pruning'
    if stage_mode == 'completion_only':
        return 'completion'

    ratio = (epoch + 1) / float(total_epochs)

    if deterministic_stage_mode == 'completion_dominant':
        if ratio <= 0.20:
            return 'raw'
        return 'completion'

    if ratio <= 0.20:
        return 'raw'
    elif ratio <= 0.85:
        return 'completion'
    else:
        return 'pruning'


def build_subgraph_batch(indices, subg_set, adj_view, feat_view, subgraph_size, feature_size, device):
    batch_adj_list, batch_feat_list = [], []
    current_batch_size = len(indices)

    pad_adj_row_b = torch.zeros((current_batch_size, 1, subgraph_size), device=device)
    pad_adj_col_b = torch.zeros((current_batch_size, subgraph_size + 1, 1), device=device)
    pad_adj_col_b[:, -1, :] = 1.
    pad_feat_row_b = torch.zeros((current_batch_size, 1, feature_size), device=device)

    for i in indices:
        batch_adj_list.append(adj_view[:, subg_set[i], :][:, :, subg_set[i]])
        batch_feat_list.append(feat_view[:, subg_set[i], :])

    b_adj = torch.cat(batch_adj_list).to(device)
    b_adj = torch.cat((b_adj, pad_adj_row_b), dim=1)
    b_adj = torch.cat((b_adj, pad_adj_col_b), dim=2)

    b_feat = torch.cat(batch_feat_list).to(device)
    b_feat = torch.cat((b_feat[:, :-1, :], pad_feat_row_b, b_feat[:, -1:, :]), dim=1)

    return b_adj, b_feat


def get_confidence_thresholds(pseudo_ano_score, low_q, high_q):
    low_thr = torch.quantile(pseudo_ano_score.detach(), low_q)
    high_thr = torch.quantile(pseudo_ano_score.detach(), high_q)
    if high_thr < low_thr:
        high_thr = low_thr
    return low_thr, high_thr


def compute_total_loss(h_v1, h_v2, g_v1, g_v2, logits_v1, logits_v2, batch_labels,
                       pseudo_ano_score, ano_sim_matrix, node_gate, indices, args, device,
                       conf_low_thr, conf_high_thr, normal_prototype, b_xent, cross_ent_loss, epoch):
    loss_dict = {}

    loss_anomaly = b_xent(logits_v1, batch_labels) + b_xent(logits_v2, batch_labels)
    loss_dict["bce_raw"] = loss_anomaly
    loss_dict["bce"] = torch.mean(loss_anomaly)

    pred_h_12, pred_h_21 = torch.mm(h_v1, h_v2.T), torch.mm(h_v2, h_v1.T)
    pred_g_12, pred_g_21 = torch.mm(g_v1, g_v2.T), torch.mm(g_v2, g_v1.T)

    cl_labels = torch.arange(pred_h_12.shape[0], device=device)
    loss_dict["contrastive"] = (
                                       cross_ent_loss(pred_h_12 / args.tau, cl_labels) +
                                       cross_ent_loss(pred_h_21 / args.tau, cl_labels) +
                                       cross_ent_loss(pred_g_12 / args.tau, cl_labels) +
                                       cross_ent_loss(pred_g_21 / args.tau, cl_labels)
                               ) / 4

    pseudo_batch = pseudo_ano_score[indices].detach()
    conf_normal_mask = (pseudo_batch <= conf_low_thr).float()
    conf_anomaly_mask = (pseudo_batch >= conf_high_thr).float()
    conf_mask = ((conf_normal_mask + conf_anomaly_mask) > 0).float()

    mean_h, mean_g = 0.5 * (h_v1 + h_v2), 0.5 * (g_v1 + g_v2)
    sg_dist = torch.norm(mean_h - mean_g, p=2, dim=1)

    normal_w = conf_normal_mask * (1.0 - pseudo_batch)
    anomaly_w = conf_anomaly_mask * pseudo_batch

    loss_align_normal = torch.sum(normal_w * (sg_dist ** 2)) / (torch.sum(normal_w) + 1e-12)
    loss_separate_anomaly = torch.sum(anomaly_w * (F.relu(args.decouple_margin - sg_dist) ** 2)) / (
            torch.sum(anomaly_w) + 1e-12)
    loss_dict["decouple"] = loss_align_normal + loss_separate_anomaly

    gate_batch = node_gate[indices]
    gate_pair = 0.5 * (gate_batch.unsqueeze(1) + gate_batch.unsqueeze(0))
    gate_target = ano_sim_matrix[indices][:, indices].detach()
    pair_mask = conf_mask.unsqueeze(1) * conf_mask.unsqueeze(0)
    gate_diff_sq = (gate_pair - gate_target) ** 2
    loss_dict["routing_gate"] = torch.sum(pair_mask * gate_diff_sq) / (torch.sum(pair_mask) + 1e-12)

    z_batch = 0.5 * (mean_h + mean_g)
    if torch.sum(conf_normal_mask) > 0:
        batch_proto = torch.sum(z_batch * conf_normal_mask.unsqueeze(1), dim=0) / (torch.sum(conf_normal_mask) + 1e-12)
        updated_prototype = args.proto_momentum * normal_prototype + (1.0 - args.proto_momentum) * batch_proto.detach()
    else:
        updated_prototype = normal_prototype

    proto_ref = updated_prototype.detach()
    proto_dist = torch.norm(z_batch - proto_ref.unsqueeze(0), p=2, dim=1)
    loss_dict["proto"] = torch.sum(conf_normal_mask * (proto_dist ** 2)) / (torch.sum(conf_normal_mask) + 1e-12)
    loss_dict["boundary"] = torch.sum(conf_anomaly_mask * (F.relu(args.decouple_margin - proto_dist) ** 2)) / (
            torch.sum(conf_anomaly_mask) + 1e-12)

    if epoch < args.conf_loss_warmup:
        lambda_decouple_eff = 0.0
        lambda_proto_eff = 0.0
        lambda_boundary_eff = 0.0
    else:
        lambda_decouple_eff = args.lambda_decouple * args.conf_loss_scale
        lambda_proto_eff = args.lambda_proto * args.conf_loss_scale
        lambda_boundary_eff = args.lambda_boundary * args.conf_loss_scale

    loss_dict["lambda_decouple_eff"] = torch.tensor(lambda_decouple_eff, device=device)
    loss_dict["lambda_proto_eff"] = torch.tensor(lambda_proto_eff, device=device)
    loss_dict["lambda_boundary_eff"] = torch.tensor(lambda_boundary_eff, device=device)

    loss_dict["total"] = (
            args.lambda_intra * loss_dict["bce"]
            + args.alpha * args.lambda_inter * loss_dict["contrastive"]
            + lambda_decouple_eff * loss_dict["decouple"]
            + args.lambda_gate * loss_dict["routing_gate"]
            + lambda_proto_eff * loss_dict["proto"]
            + lambda_boundary_eff * loss_dict["boundary"]
    )
    loss_dict["updated_prototype"] = updated_prototype
    return loss_dict


def get_output_dirs(args):
    if args.is_ablation:
        out_json_dir = os.path.join(args.save_root, 'ablation_json')
        out_npz_dir = os.path.join(args.save_root, 'ablation_npz')
    elif args.is_sensitivity:
        out_json_dir = os.path.join(args.save_root, 'sensitivity_json')
        out_npz_dir = os.path.join(args.save_root, 'sensitivity_npz')
    else:
        out_json_dir = os.path.join(args.save_root, 'jsonresult')
        out_npz_dir = os.path.join(args.save_root, 'npzresult')

    os.makedirs(out_json_dir, exist_ok=True)
    os.makedirs(out_npz_dir, exist_ok=True)
    return out_json_dir, out_npz_dir


def main():
    args = parse_args()
    set_seed(args.seed, deterministic=(not args.fast_cuda))

    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    print(f'Dataset: {args.dataset} | Exp: {args.exp_name} | Mode: {args.routing_mode} | Stage: {args.train_stage}')
    print(f'Using device: {device}')

    save_dir = os.path.join(args.save_root, 'RGRGAD', 'results')
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f'best_model_{args.dataset}_{args.exp_name}.ckpt')

    adj_matrix, feat_data, anomaly_labels = load_mat(args.dataset, args.data_dir)
    feat_data, _ = preprocess_features(feat_data)

    dgl_g = adj_to_dgl_graph(adj_matrix).to(device)

    num_nodes = feat_data.shape[0]
    feature_size = feat_data.shape[1]

    adj_tens = dgl_g.adjacency_matrix().to_dense().clone().detach().to(device)
    node_degrees = adj_tens.sum(0).detach().cpu().numpy().squeeze()
    degree_tensor = torch.tensor(node_degrees, dtype=torch.float32, device=device)
    degree_tensor = (degree_tensor - degree_tensor.min()) / (degree_tensor.max() - degree_tensor.min() + 1e-12)

    adj_tens = adj_tens + torch.eye(adj_tens.size(0), device=device)
    adj_matrix_norm = normalize_adj(adj_matrix)
    adj_matrix_norm = (adj_matrix_norm + sp.eye(adj_matrix_norm.shape[0])).todense()

    feat_data_tensor = torch.FloatTensor(np.asarray(feat_data)[np.newaxis]).to(device)
    adj_matrix_tensor = torch.FloatTensor(np.asarray(adj_matrix_norm)[np.newaxis]).to(device)

    gcl_model = Model(feature_size, args.embedding_dim, 'prelu', args.neg_sam_rat, args.readout).to(device)
    routing_gate = RoutingGate(hidden_dim=16).to(device)

    optimizer = torch.optim.Adam(
        list(gcl_model.parameters()) + list(routing_gate.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    amp_enabled = args.amp and torch.cuda.is_available()
    scaler = GradScaler(enabled=amp_enabled)

    b_xent = nn.BCEWithLogitsLoss(
        reduction='none',
        pos_weight=torch.tensor([args.neg_sam_rat], device=device)
    )
    cross_ent_loss = nn.CrossEntropyLoss().to(device)

    best_loss = 1e9
    best_ep = 0
    num_batches = num_nodes // args.batch_size + 1

    ano_sim_matrix = torch.ones((num_nodes, num_nodes), device=device)
    ema_pseudo_score = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    normal_prototype = torch.zeros(args.embedding_dim, dtype=torch.float32, device=device)
    epoch_node_loss_buffer = torch.zeros((num_nodes, 1), device=device)
    loss_hist_list = []

    print("Precomputing global feature similarity matrix...")
    with torch.no_grad():
        norm_raw_features = F.normalize(feat_data_tensor.squeeze(), p=2, dim=1)
        # sim_matrix = torch.mm(norm_raw_features, norm_raw_features.t())
        # 1. 先在 CPU 上计算这个巨大的 N x N 矩阵
        norm_raw_features_cpu = norm_raw_features.cpu()
        sim_matrix_cpu = torch.mm(norm_raw_features_cpu, norm_raw_features_cpu.t())

        # 2. 如果后续代码强烈要求在 GPU 上运行，可以再放回去；
        # 如果可以，建议后续直接在 CPU 上操作这个 sim_matrix
        sim_matrix = sim_matrix_cpu.to(norm_raw_features.device)

        # 清理内存
        del norm_raw_features_cpu
        torch.cuda.empty_cache()
        sim_matrix = torch.clamp(sim_matrix, 0, 1)
        sim_matrix = sim_matrix - torch.diag_embed(torch.diag(sim_matrix))
        sim_matrix = sim_matrix.detach().to(device)

    with tqdm(total=args.train_epoch, desc='Training', ncols=100) as prog_bar:
        for epoch in range(args.train_epoch):
            raw_pseudo_score = epoch_node_loss_buffer.squeeze().detach()
            raw_pseudo_score = (raw_pseudo_score - raw_pseudo_score.min()) / (
                    raw_pseudo_score.max() - raw_pseudo_score.min() + 1e-12
            )

            ema_pseudo_score = raw_pseudo_score if epoch == 0 else (
                    args.ema_momentum * ema_pseudo_score + (1.0 - args.ema_momentum) * raw_pseudo_score
            )

            pseudo_ano_score = torch.full_like(ema_pseudo_score,
                                               0.5) if epoch < args.routing_warmup else ema_pseudo_score
            conf_low_thr, conf_high_thr = get_confidence_thresholds(
                pseudo_ano_score, args.conf_low_q, args.conf_high_q
            )

            node_gate_epoch, learned_routing_weight = routing_gate(
                pseudo_ano_score.detach(),
                degree_tensor.detach()
            )
            learned_routing_weight_for_aug = learned_routing_weight.detach()

            epoch_node_loss_buffer = torch.zeros((num_nodes, 1), device=device)
            gcl_model.train()

            all_indices = list(range(num_nodes))
            random.shuffle(all_indices)

            total_epoch_bce_loss = 0.
            cur_loss_matrix = torch.zeros((num_nodes, 2), device=device)

            if args.disable_structural_refinement:
                graph_v1 = dgl_g
                graph_v2 = dgl_g
                feature_v1 = drop_node_features(feat_data_tensor.squeeze(), 0.2).unsqueeze(0)
                feature_v2 = drop_node_features(feat_data_tensor.squeeze(), 0.2).unsqueeze(0)
                adj_v1 = adj_matrix_tensor
                adj_v2 = adj_matrix_tensor
            else:
                if args.deterministic_stage:
                    stage = select_deterministic_stage(
                        epoch, args.train_epoch, args.train_stage, args.deterministic_stage_mode
                    )
                else:
                    do_pruning = select_augmentation_stage(
                        epoch, args.train_epoch, args.train_stage, args.curriculum_power
                    )
                    stage = 'pruning' if do_pruning else 'completion'

                if stage == 'raw':
                    graph_v1 = dgl_g
                    graph_v2 = dgl_g
                    feature_v1 = drop_node_features(feat_data_tensor.squeeze(), 0.2).unsqueeze(0)
                    feature_v2 = drop_node_features(feat_data_tensor.squeeze(), 0.2).unsqueeze(0)
                    adj_v1 = adj_matrix_tensor
                    adj_v2 = adj_matrix_tensor
                elif stage == 'pruning':
                    graph_v1, adj_v1 = dgl_g, adj_matrix_tensor
                    graph_v2, feature_v1, feature_v2, adj_v2 = redundancy_pruning(
                        dgl_g, adj_tens, sim_matrix, feat_data_tensor.squeeze(),
                        node_degrees, 0.2, 0.2, args.threshold
                    )
                else:
                    graph_v1, graph_v2, feature_v1, feature_v2, adj_v1, adj_v2 = neighbor_completion(
                        dgl_g, adj_tens, sim_matrix, ano_sim_matrix, pseudo_ano_score,
                        feat_data_tensor.squeeze(), node_degrees,
                        0.2, 0.2, 0.2, 0.2, args.threshold, device,
                        routing_mode=args.routing_mode,
                        routing_weight_override=learned_routing_weight_for_aug,
                        routing_fusion=args.routing_fusion,
                        beta_feat=args.beta_feat,
                        beta_ano=args.beta_ano,
                        beta_route=args.beta_route
                    )

            subg_set1 = generate_rwr_subgraph(graph_v1, args.subgraph_size)
            subg_set2 = generate_rwr_subgraph(graph_v2, args.subgraph_size)

            for batch_num_idx in range(num_batches):
                optimizer.zero_grad(set_to_none=True)

                is_last_batch = (batch_num_idx == (num_batches - 1))
                start_idx = batch_num_idx * args.batch_size
                end_idx = None if is_last_batch else (batch_num_idx + 1) * args.batch_size
                indices = all_indices[start_idx:end_idx]

                if len(indices) == 0:
                    continue

                current_batch_size = len(indices)
                batch_labels = torch.cat((
                    torch.ones(current_batch_size),
                    torch.zeros(current_batch_size * args.neg_sam_rat)
                )).unsqueeze(1).to(device)

                b_adj_v1, b_feat_v1 = build_subgraph_batch(
                    indices, subg_set1, adj_v1, feature_v1,
                    args.subgraph_size, feature_size, device
                )
                b_adj_v2, b_feat_v2 = build_subgraph_batch(
                    indices, subg_set2, adj_v2, feature_v2,
                    args.subgraph_size, feature_size, device
                )

                with autocast(enabled=amp_enabled):
                    logits_v1, h_v1, _, g_v1 = gcl_model(b_feat_v1, b_adj_v1)
                    logits_v2, h_v2, _, g_v2 = gcl_model(b_feat_v2, b_adj_v2)

                    # 每个 batch 重新计算 gate，避免复用同一计算图导致反向传播不稳定。
                    node_gate_epoch = routing_gate.forward_nodes(
                        pseudo_ano_score.detach(),
                        degree_tensor.detach()
                    )
                    loss_dict = compute_total_loss(
                        h_v1, h_v2, g_v1, g_v2, logits_v1, logits_v2, batch_labels,
                        pseudo_ano_score, ano_sim_matrix, node_gate_epoch, indices,
                        args, device, conf_low_thr, conf_high_thr, normal_prototype,
                        b_xent, cross_ent_loss, epoch
                    )

                normal_prototype = loss_dict["updated_prototype"].detach()

                scaler.scale(loss_dict["total"]).backward()
                scaler.step(optimizer)
                scaler.update()

                batch_bce_loss_val = loss_dict["bce"].detach().item()
                epoch_node_loss_buffer[indices] = loss_dict["bce_raw"][:current_batch_size].detach()

                # [防显存泄漏 OOM 核心修复]
                cur_loss_matrix[indices] = torch.cat((
                    loss_dict["bce_raw"][:current_batch_size].detach(),
                    loss_dict["bce_raw"][current_batch_size:].detach()
                ), dim=1)

                if not is_last_batch:
                    total_epoch_bce_loss += batch_bce_loss_val

            mean_epoch_bce = (
                                     total_epoch_bce_loss * args.batch_size + batch_bce_loss_val * current_batch_size
                             ) / num_nodes

            loss_hist_list.append(cur_loss_matrix)
            window_size = 5
            if len(loss_hist_list) >= window_size:
                sim_calc_matrix = torch.cat(loss_hist_list[-window_size:], dim=1)
                mean_pos = torch.mean(sim_calc_matrix[:, 0::2], dim=1)
                var_pos = torch.var(sim_calc_matrix[:, 0::2], dim=1)
                mean_neg = torch.mean(sim_calc_matrix[:, 1::2], dim=1)
                var_neg = torch.var(sim_calc_matrix[:, 1::2], dim=1)
                sim_calc_matrix = torch.cat([
                    sim_calc_matrix,
                    mean_pos.unsqueeze(1),
                    var_pos.unsqueeze(1),
                    mean_neg.unsqueeze(1),
                    var_neg.unsqueeze(1)
                ], dim=1)
                ano_sim_matrix = torch.sigmoid(torch.mm(sim_calc_matrix, sim_calc_matrix.t()) * 0.07)
                loss_hist_list = loss_hist_list[-window_size:]

            if mean_epoch_bce < best_loss:
                best_loss = mean_epoch_bce
                best_ep = epoch
                checkpoint = {
                    'epoch': best_ep,
                    'gcl_model_state': gcl_model.state_dict(),
                    'routing_gate_state': routing_gate.state_dict(),
                    'normal_prototype': normal_prototype.detach().cpu(),
                    'args': vars(args),
                    'best_loss': best_loss
                }
                torch.save(checkpoint, ckpt_path)

            prog_bar.set_postfix(bce_loss=f"{mean_epoch_bce:.4f}")
            prog_bar.update(1)

            # [防显存泄漏 OOM 核心修复]
            if 'graph_v1' in locals():
                del graph_v1, graph_v2, feature_v1, feature_v2, adj_v1, adj_v2
            torch.cuda.empty_cache()

    print(f'Loading Best Epoch: {best_ep}')
    checkpoint = torch.load(ckpt_path, map_location=device)
    gcl_model.load_state_dict(checkpoint['gcl_model_state'])
    gcl_model.eval()

    multi_round_scores = np.zeros((args.test_rounds, num_nodes), dtype=np.float32)

    with tqdm(total=args.test_rounds, desc='Testing', ncols=100) as prog_bar_test:
        for round_idx in range(args.test_rounds):
            all_indices = list(range(num_nodes))
            random.shuffle(all_indices)
            subg_set = generate_rwr_subgraph(dgl_g, args.subgraph_size)

            for batch_num_idx in range(num_batches):
                is_last_batch = (batch_num_idx == (num_batches - 1))
                start_idx = batch_num_idx * args.batch_size
                end_idx = None if is_last_batch else (batch_num_idx + 1) * args.batch_size
                indices = all_indices[start_idx:end_idx]

                if len(indices) == 0:
                    continue

                current_batch_size = len(indices)
                b_adj, b_feat = build_subgraph_batch(
                    indices, subg_set, adj_matrix_tensor, feat_data_tensor,
                    args.subgraph_size, feature_size, device
                )

                with torch.no_grad():
                    with autocast(enabled=amp_enabled):
                        logits_out = gcl_model(b_feat, b_adj)[0]
                        logits_out = torch.sigmoid(torch.squeeze(logits_out))

                score_batch = - (
                        logits_out[:current_batch_size] - logits_out[current_batch_size:]).detach().cpu().numpy()
                multi_round_scores[round_idx, indices] = score_batch

            prog_bar_test.update(1)

    final_anomaly_scores = np.mean(multi_round_scores, axis=0)
    auc_result = roc_auc_score(anomaly_labels, final_anomaly_scores)
    fpr, tpr, thresholds = roc_curve(anomaly_labels, final_anomaly_scores)
    precision, recall, pr_thresholds = precision_recall_curve(anomaly_labels, final_anomaly_scores)
    ap_result = average_precision_score(anomaly_labels, final_anomaly_scores)

    labels_np = np.asarray(anomaly_labels).astype(np.int32)
    scores_np = np.asarray(final_anomaly_scores)
    K = int(labels_np.sum())
    topk_indices = np.argsort(scores_np)[-K:] if K > 0 else np.array([], dtype=np.int64)
    pred_topk = np.zeros_like(labels_np, dtype=np.int32)
    if K > 0:
        pred_topk[topk_indices] = 1

    total_anomalies = int(labels_np.sum())
    tp = int(labels_np[topk_indices].sum()) if K > 0 else 0
    precision_at_k = tp / float(K) if K > 0 else 0.0
    recall_at_k = tp / float(total_anomalies) if total_anomalies > 0 else 0.0
    f1_at_k = 2 * precision_at_k * recall_at_k / (precision_at_k + recall_at_k + 1e-12)

    print('====================================')
    print(f'FINAL AUC ({args.dataset}, {args.exp_name}): {auc_result:.4f}')
    print('====================================')

    # ==========================================
    # 🌟 [完美修复] 提取最佳模型的全图 Embedding
    # ==========================================
    print("正在提取最终的 Node Embeddings...")
    gcl_model.eval()

    # 提前准备默认值，以防提取完全失败，保证主流程跑完并保存 npz
    final_embeddings = np.zeros((num_nodes, args.embedding_dim), dtype=np.float32)

    with torch.no_grad():
        with autocast(enabled=amp_enabled):
            try:
                # 修复核心：将全图复制一次，构建 batch_size=2，绕过对比判别器的切片报错
                dummy_feat = torch.cat([feat_data_tensor, feat_data_tensor], dim=0)
                dummy_adj = torch.cat([adj_matrix_tensor, adj_matrix_tensor], dim=0)

                _, h_final, _, _ = gcl_model(dummy_feat, dummy_adj)

                # 提取第一份图的特征作为结果
                if h_final.ndim == 3:
                    final_embeddings = h_final[0].detach().cpu().numpy()
                elif h_final.ndim == 2:
                    final_embeddings = h_final[:num_nodes].detach().cpu().numpy()
            except Exception as e:
                print(f"\n⚠️ 伪批次提取失败 ({e})，启用备用策略...")
                try:
                    # 如果还是报错，尝试直接调用底层的 gcn 模块（跳过判别器前向）
                    if hasattr(gcl_model, 'gcn'):
                        h_final = gcl_model.gcn(feat_data_tensor, adj_matrix_tensor)
                    elif hasattr(gcl_model, 'embed'):
                        h_final = gcl_model.embed(feat_data_tensor, adj_matrix_tensor)
                    else:
                        raise ValueError("找不到 GCN 提取模块")
                    final_embeddings = h_final.squeeze().detach().cpu().numpy()
                except Exception as inner_e:
                    print(f"⚠️ 提取 Embeddings 彻底失败，使用全 0 矩阵代替以保存 AUC。({inner_e})")
    # ==========================================

    dataset_lower = args.dataset.lower()
    if args.json_only:
        json_root = os.path.join(args.json_result_root, dataset_lower)
        os.makedirs(json_root, exist_ok=True)
        json_path = os.path.join(
            json_root,
            f"{dataset_lower}_{args.exp_name}_seed{args.seed}.json"
        )

        result_dict = {
            "method": "routing_aware",
            "experiment": args.exp_name,
            "dataset": dataset_lower,
            "seed": int(args.seed),
            "hyperparameters": vars(args),
            "module_mapping": {
                "RCE": "Routing Confidence Estimation",
                "RGSR": "Routing-Guided Structural Refinement",
                "IAC": "Intra-view Anomaly Contrast",
                "IRC": "Inter-view Refinement Contrast"
            },
            "ablation_design": {
                "All": "Full model",
                "w_o_RCE": "Remove routing confidence estimation and use feature-only routing.",
                "w_o_RGSR": "Remove routing-guided structural refinement and use raw graph views.",
                "w_o_IAC": "Remove or weaken intra-view anomaly contrast.",
                "w_o_IRC": "Remove inter-view refinement contrast."
            },
            "metrics": {
                "auc": float(auc_result),
                "ap": float(ap_result),
                "precision_at_k": float(precision_at_k),
                "recall_at_k": float(recall_at_k),
                "f1_at_k": float(f1_at_k),
                "k": int(K),
                "num_nodes": int(num_nodes),
                "num_anomalies": int(total_anomalies)
            },
            "roc_data": {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "thresholds": thresholds.tolist()
            },
            "pr_data": {
                "precision": precision.tolist(),
                "recall": recall.tolist(),
                "thresholds": pr_thresholds.tolist()
            },
            "rank_data": {
                "topk_indices": topk_indices.tolist(),
                "topk_labels": labels_np[topk_indices].astype(int).tolist() if K > 0 else [],
                "topk_scores": scores_np[topk_indices].astype(float).tolist() if K > 0 else []
            },
            "node_data": {
                "node_indices": list(range(num_nodes)),
                "labels": labels_np.astype(int).tolist(),
                "scores": scores_np.astype(float).tolist(),
                "pred_topk": pred_topk.astype(int).tolist()
            },
            "embedding_data": {
                "shape": list(final_embeddings.shape),
                "values": final_embeddings.astype(float).tolist()
            },
            "plot_ready_data": {
                "roc_curve": {
                    "x": fpr.tolist(),
                    "y": tpr.tolist()
                },
                "pr_curve": {
                    "x": recall.tolist(),
                    "y": precision.tolist()
                },
                "score_histogram": {
                    "scores": scores_np.astype(float).tolist(),
                    "labels": labels_np.astype(int).tolist()
                },
                "embedding_scatter": {
                    "embeddings": final_embeddings.astype(float).tolist(),
                    "labels": labels_np.astype(int).tolist(),
                    "scores": scores_np.astype(float).tolist()
                }
            }
        }

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result_dict, f, indent=4, ensure_ascii=False)

        print(f"[*] JSON-only result saved -> {json_path}")
        return

    out_json_dir, out_npz_dir = get_output_dirs(args)

    result_dict = {
        "method": "routing_aware",
        "experiment": args.exp_name,
        "dataset": dataset_lower,
        "hyperparameters": vars(args),
        "metrics": {"auc": float(auc_result)},
        "roc_data": {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": thresholds.tolist()
        }
    }

    json_path = os.path.join(out_json_dir, f'{dataset_lower}_{args.exp_name}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, indent=4, ensure_ascii=False)

    npz_path = os.path.join(out_npz_dir, f'{dataset_lower}_{args.exp_name}.npz')

    # 将 embeddings 一并打包存入 NPZ 文件中
    np.savez_compressed(
        npz_path,
        scores=final_anomaly_scores.astype(np.float32),
        labels=np.asarray(anomaly_labels).astype(np.int32),
        embeddings=final_embeddings
    )

    print(f"[*] 结果已保存:")
    print(f"    JSON -> {json_path}")
    print(f"    NPZ  -> {npz_path} (已包含 embeddings)")


if __name__ == '__main__':
    main()
