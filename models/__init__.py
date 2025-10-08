# Copyright (c) Facebook, Inc. and its affiliates.
from .model_3detr import build_3detr
from .model_3sdf import build_3sdf

MODEL_FUNCS = {
    "3detr": build_3detr,
    "3sdf" : build_3sdf
}

def build_model(args, dataset_config):
    model, processor = MODEL_FUNCS[args.model_name](args, dataset_config)
    return model, processor