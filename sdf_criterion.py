# Copyright (c) Facebook, Inc. and its affiliates.
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from utils.box_util import generalized_box3d_iou
from utils.dist import all_reduce_average
from utils.misc import huber_loss
from scipy.optimize import linear_sum_assignment

from icecream import ic


class HungarianMatcher(nn.Module):
    def __init__(self):
        """
        这个匹配器只负责对给定的代价矩阵执行匈牙利算法。
        它不计算任何代价，只进行匹配。
        """
        super().__init__()

    @torch.no_grad()
    def forward(self, cost_matrix, nactual_gt):
        """
        Args:
            cost_matrix (torch.Tensor): 代价矩阵，维度为 [batch_size, num_queries, num_targets]。
            nactual_gt (torch.Tensor): 每个样本中真实目标的数量，维度为 [batch_size]。
        Returns:
            dict: 包含匹配结果的字典。
        """
        batch_size, nprop = cost_matrix.shape[0], cost_matrix.shape[1]
        assignments = []
        
        for b in range(batch_size):
            num_gt = nactual_gt[b].item()
            if num_gt > 0:
                cost = cost_matrix[b, :, :num_gt].cpu()
                assign = linear_sum_assignment(cost)
                assign = [
                    torch.from_numpy(x).long().to(device=cost_matrix.device)
                    for x in assign
                ]
            else:
                assign = []
            assignments.append(assign)

        per_prop_gt_inds = torch.zeros(
            [batch_size, nprop], dtype=torch.int64, device=cost_matrix.device
        )
        proposal_matched_mask = torch.zeros(
            [batch_size, nprop], dtype=torch.float32, device=cost_matrix.device
        )

        for b in range(batch_size):
            if len(assignments[b]) > 0:
                prop_indices, gt_indices = assignments[b]
                per_prop_gt_inds[b, prop_indices] = gt_indices
                proposal_matched_mask[b, prop_indices] = 1

        return {
            "assignments": assignments,
            "per_prop_gt_inds": per_prop_gt_inds,
            "proposal_matched_mask": proposal_matched_mask,
        }


class SetCriterion(nn.Module):
    def __init__(self, matcher, loss_weight_dict, num_surface, num_near, num_space):
        super().__init__()
        self.matcher = matcher
        self.loss_weight_dict = loss_weight_dict
        self.num_surface = num_surface
        self.num_near = num_near
        self.num_space = num_space

        self.loss_functions = {
            "loss_sdf": self.loss_sdf,
        }

    def loss_sdf(self, outputs, targets, assignments, gt_instance_map_padded):
        pred_sdfs = outputs["pred_sdfs"]  # [bs, n_pred, n_points]
        gt_sdfs_val = targets["query"]["sdf"]  # [bs, n_points]
        gt_sdfs_instance = targets["query"]["ins"]  # [bs, n_points]
        bs, n_pred, n_points = pred_sdfs.shape

        matched_gt_indices = assignments["per_prop_gt_inds"]  # [bs, n_pred]

        # 从匹配的索引 (0, 1, ...) 映射回真实的 instance ID
        expanded_map = gt_instance_map_padded.unsqueeze(1).expand(-1, n_pred, -1)
        matched_gt_instance_ids = torch.gather(expanded_map, 2, matched_gt_indices.unsqueeze(-1)).squeeze(-1)

        # loss_mask[b, j, p] is 1 if gt_sdfs_instance[b, p] == matched_gt_instance_ids[b, j]
        loss_mask = (gt_sdfs_instance.unsqueeze(1) == matched_gt_instance_ids.unsqueeze(2))
        
        target_sdfs = gt_sdfs_val.unsqueeze(1).expand(-1, n_pred, -1)
        
        loss = F.l1_loss(pred_sdfs, target_sdfs, reduction='none')
        
        # 应用 instance mask
        loss = loss * loss_mask
        
        # 应用 point weights
        weights = torch.ones(n_points, device=pred_sdfs.device)
        weights[:self.num_surface] = self.loss_weight_dict["loss_sdf_weight_surface"]
        weights[self.num_surface:self.num_surface + self.num_near] = self.loss_weight_dict["loss_sdf_weight_near"]
        weights[self.num_surface + self.num_near:] = self.loss_weight_dict["loss_sdf_weight_space"]
        
        loss = loss * weights.view(1, 1, -1)
        
        # 只考虑匹配上的预测
        matched_mask = assignments["proposal_matched_mask"].unsqueeze(-1)
        loss = loss * matched_mask
        
        num_matches = assignments["proposal_matched_mask"].sum()
        if num_matches > 0:
            total_loss = loss.sum() / num_matches
        else:
            total_loss = torch.tensor(0.0, device=pred_sdfs.device)
            
        return {"loss_sdf": total_loss}

    def single_output_forward(self, outputs, targets):
        pred_sdfs = outputs["pred_sdfs"]
        gt_sdfs_val = targets["query"]["sdf"]
        gt_sdfs_instance = targets["query"]["ins"]
        bs, n_pred, n_points = pred_sdfs.shape

        # --- 1. 计算代价矩阵 ---
        unique_instances = [torch.unique(gt_sdfs_instance[b]) for b in range(bs)]
        n_gt_list = [len(u[u!=-1]) for u in unique_instances]
        nactual_gt = torch.tensor(n_gt_list, device=pred_sdfs.device)
        n_gt_max = max(n_gt_list) if n_gt_list else 0

        cost_matrix = torch.zeros(bs, n_pred, n_gt_max, device=pred_sdfs.device)
        gt_instance_map_padded = torch.full((bs, n_gt_max), -1, dtype=torch.long, device=pred_sdfs.device)

        weights = torch.ones(n_points, device=pred_sdfs.device)
        weights[:self.num_surface] = self.loss_weight_dict["loss_sdf_weight_surface"]
        weights[self.num_surface:self.num_surface + self.num_near] = self.loss_weight_dict["loss_sdf_weight_near"]
        weights[self.num_surface + self.num_near:] = self.loss_weight_dict["loss_sdf_weight_space"]

        # for b in range(bs):
        #     # 过滤掉-1等无效instance id
        #     u_b = unique_instances[b][unique_instances[b]!=-1]
        #     gt_instance_map_padded[b, :len(u_b)] = u_b
        #     ic(u_b)
            
        #     for gt_idx, inst_id in enumerate(u_b):
        #         ic(gt_idx,inst_id)
        #         instance_mask = (gt_sdfs_instance[b] == inst_id)
        #         gt_sdf_b = gt_sdfs_val[b].unsqueeze(0)
                
        #         loss = torch.abs(pred_sdfs[b] - gt_sdf_b)
        #         weighted_loss = loss * weights.view(1, -1)
                
        #         cost = torch.where(instance_mask.unsqueeze(0), weighted_loss, torch.tensor(0.0, device=pred_sdfs.device))
        #         cost_matrix[b, :, gt_idx] = cost.sum(dim=1)

        for b in range(bs):
            # 过滤掉-1等无效instance id
            u_b = unique_instances[b][unique_instances[b]!=-1]
            n_gt = len(u_b)
            if n_gt == 0:
                continue # 如果没有真实物体，直接跳过

            gt_instance_map_padded[b, :n_gt] = u_b
            
            gt_sdf_b = gt_sdfs_val[b].unsqueeze(0)
            weighted_loss = torch.abs(pred_sdfs[b] - gt_sdf_b) * weights.view(1, -1)
            # weighted_loss 的形状: (num_predictions, num_points)

            # 2. 一次性生成所有 instance 的 mask
            # gt_sdfs_instance[b] 形状: (num_points,)
            # u_b 形状: (n_gt,)
            # all_masks 形状: (n_gt, num_points)
            all_masks = (gt_sdfs_instance[b].unsqueeze(0) == u_b.unsqueeze(1))
            
            # 3. 使用矩阵乘法高效地计算 cost_matrix 的所有列
            # weighted_loss 形状: (num_predictions, num_points)
            # all_masks.float().T 形状: (num_points, n_gt)
            # matmul 结果形状: (num_predictions, n_gt)
            # 这一个操作就完成了原先整个内层循环的工作
            all_costs_for_b = torch.matmul(weighted_loss, all_masks.float().T)

            cost_matrix[b, :, :n_gt] = all_costs_for_b

        # --- 2. 执行匹配 ---
        assignments = self.matcher(cost_matrix, nactual_gt)

        # --- 3. 计算损失 ---
        losses = {}
        for k in self.loss_functions:
            loss_wt_key = k + "_weight"
            if (
                loss_wt_key in self.loss_weight_dict
                and self.loss_weight_dict[loss_wt_key] > 0
            ) or loss_wt_key not in self.loss_weight_dict:
                curr_loss = self.loss_functions[k](outputs, targets, assignments, gt_instance_map_padded)
                losses.update(curr_loss)

        final_loss = 0
        # Correctly calculate the final loss by applying the main sdf loss weight
        if "loss_sdf" in losses and "loss_sdf_weight" in self.loss_weight_dict:
            sdf_loss = losses["loss_sdf"] * self.loss_weight_dict["loss_sdf_weight"]
            final_loss += sdf_loss
            losses["loss_sdf"] = sdf_loss # Update loss_dict with weighted loss

        return final_loss, losses

    def forward(self, outputs, targets):
        loss, loss_dict = self.single_output_forward(outputs["outputs"], targets)

        if "aux_outputs" in outputs:
            for k in range(len(outputs["aux_outputs"])):
                interm_loss, interm_loss_dict = self.single_output_forward(
                    outputs["aux_outputs"][k], targets
                )

                loss += interm_loss
                for interm_key in interm_loss_dict:
                    loss_dict[f"{interm_key}_{k}"] = interm_loss_dict[interm_key]
        return loss, loss_dict


def build_criterion(args, dataset_config):
    matcher = HungarianMatcher()

    loss_weight_dict = {
        "loss_sdf_weight": args.loss_sdf_weight,
        "loss_sdf_weight_surface": args.loss_sdf_weight_surface,
        "loss_sdf_weight_near": args.loss_sdf_weight_near,
        "loss_sdf_weight_space": args.loss_sdf_weight_space,
    }
    criterion = SetCriterion(
        matcher, 
        loss_weight_dict,
        num_surface=args.num_surface_points,
        num_near=args.num_near_points,
        num_space=args.num_space_points,
    )
    return criterion
