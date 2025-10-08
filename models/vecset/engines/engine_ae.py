# Copyright (c) 2025, Biao Zhang.

import math
import sys
from typing import Iterable

from numpy import inner
import torch
import torch.nn.functional as F

import utils.misc as misc
import utils.lr_sched as lr_sched

from icecream import ic

def calc_iou(output, labels, threshold):
    target = torch.zeros_like(labels)
    target[labels>=threshold] = 1
    
    pred = torch.zeros_like(output)
    pred[output>=threshold] = 1

    accuracy = (pred==target).float().sum(dim=1) / target.shape[1]
    accuracy = accuracy.mean()
    intersection = (pred * target).sum(dim=1)
    union = (pred + target).gt(0).sum(dim=1) + 1e-5
    iou = intersection * 1.0 / union
    iou = iou.mean()
    return iou

def points_gradient(inputs, outputs):
    d_points = torch.ones_like(
        outputs, requires_grad=False, device=outputs.device)
    points_grad = torch.autograd.grad(
        outputs=outputs,
        inputs=inputs,
        grad_outputs=d_points,
        create_graph=True,
        retain_graph=True,
        only_inputs=True)[0]
    return points_grad

def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    log_writer=None, args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter

    optimizer.zero_grad()
    
    # criterion = torch.nn.BCEWithLogitsLoss()
    # criterion = torch.nn.L1Loss()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        # Move data to device
        surface = batch['surface_points'].to(device, non_blocking=True)
        near_points = batch['near_points'].to(device, non_blocking=True)
        near_sdf = batch['near_sdf'].to(device, non_blocking=True)
        vol_points = batch['vol_points'].to(device, non_blocking=True)
        vol_sdf = batch['vol_sdf'].to(device, non_blocking=True)

        # Combine points for model input
        points_all = torch.cat([vol_points, near_points, surface], dim=1)
        points_all = points_all.requires_grad_(True)
        
        # Combine labels for loss calculation
        labels = torch.cat([vol_sdf, near_sdf], dim=1)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=False):
            outputs = model(surface, points_all)
            output = outputs['o']


            grad = points_gradient(points_all, output)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=False):
                num_vol = vol_points.shape[1]
                num_near = near_points.shape[1]

                loss_eikonal = (grad.norm(2, dim=-1) - 1).pow(2).mean()
                loss_vol = criterion(output[:, :num_vol], labels[:, :num_vol])
                loss_near = criterion(output[:, num_vol:num_vol+num_near], labels[:, num_vol:num_vol+num_near])
                loss_surface = (output[:, num_vol+num_near:]).abs().mean()

                loss = loss_vol + 10 * loss_near + 0.001 * loss_eikonal + 1 * loss_surface


        loss_value = loss.item()

        threshold = 0

        num_vol = vol_points.shape[1]
        vol_iou = calc_iou(output[:, :num_vol], labels[:, :num_vol], threshold)
        num_near = near_points.shape[1]
        near_iou = calc_iou(output[:, num_vol:num_vol+num_near], labels[:, num_vol:], threshold)

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=False,
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)

        metric_logger.update(loss_vol=loss_vol.item())
        metric_logger.update(loss_near=loss_near.item())
        metric_logger.update(loss_eikonal=loss_eikonal.item())
        metric_logger.update(loss_surface=loss_surface.item())
        # metric_logger.update(loss_surface_normal=loss_surface_normal.item())

        metric_logger.update(vol_iou=vol_iou.item())
        metric_logger.update(near_iou=near_iou.item())

        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', max_lr, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
