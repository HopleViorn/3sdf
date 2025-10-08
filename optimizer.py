# Copyright (c) Facebook, Inc. and its affiliates.
import torch

from icecream import ic
def build_optimizer(args, model):
    decoder_params = []
    decoder_param_ids = set()
    if hasattr(model, 'pre_encoder') and hasattr(model.pre_encoder, 'get_decoder'):
        decoder_params = list(model.pre_encoder.get_decoder().parameters())
        decoder_param_ids = set(id(p) for p in decoder_params)

    params_with_decay = []
    params_without_decay = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if id(param) in decoder_param_ids:
            continue # Handled separately

        if args.filter_biases_wd and (len(param.shape) == 1 or name.endswith("bias")):
            params_without_decay.append(param)
        else:
            params_with_decay.append(param)

    param_groups = []
    if decoder_params:
        param_groups.append({"params": decoder_params, "lr": args.base_lr / 10.0, "weight_decay": args.weight_decay})

    if params_with_decay:
        param_groups.append({"params": params_with_decay, "lr": args.base_lr, "weight_decay": args.weight_decay})

    if params_without_decay:
        param_groups.append({"params": params_without_decay, "lr": args.base_lr, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(param_groups)
    return optimizer
