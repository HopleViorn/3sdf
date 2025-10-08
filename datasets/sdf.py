# Copyright (c) Facebook, Inc. and its affiliates.

""" 
Modified from https://github.com/facebookresearch/votenet
Dataset for object bounding box regression.
An axis aligned bounding box is parameterized by (cx,cy,cz) and (dx,dy,dz)
where (cx,cy,cz) is the center point of the box, dx is the x-axis length of the box.
"""
import os
import sys
import glob

import numpy as np
import torch
from torch.utils.data import Dataset

IGNORE_LABEL = -100
MEAN_COLOR_RGB = np.array([109.8, 97.2, 83.8])
DATASET_ROOT_DIR = "/home/ljr/3detr/data/test_sdf"
DATASET_METADATA_DIR = "" ## Replace with path to dataset
from icecream import ic


class SDFDatasetConfig(object):
    def __init__(self):
        self.num_semcls = 18
        self.num_angle_bin = 1


class SDFDataset(Dataset):
    def __init__(
        self,
        dataset_config,
        split_set="train",
        root_dir=None,
        meta_data_dir=None,
        num_near = 512,
        num_space = 512,
        num_surface = 1024,
        use_color=False,
        use_height=False,
        augment=False,
        use_random_cuboid=True,
        random_cuboid_min_points=30000,
    ):

        self.dataset_config = dataset_config
        self.num_near = num_near
        self.num_space = num_space
        self.num_surface = num_surface
        
        assert split_set in ["train", "val", "test", "all"]
        if root_dir is None:
            root_dir = DATASET_ROOT_DIR

        if meta_data_dir is None:
            meta_data_dir = DATASET_METADATA_DIR

        self.data_path = root_dir


        all_names = sorted(glob.glob(os.path.join(self.data_path,'*','*.npz')))

        all_names = all_names[:10000]

        if split_set == "all":
            self.names = all_names
        elif split_set in ["train", "val", "test"]:
            num_files = len(all_names)
            train_end = int(num_files * 0.9)
            val_end = int(num_files * 0.95)

            if split_set == "train":
                self.names = all_names[:train_end]
            elif split_set == "val":
                self.names = all_names[train_end:val_end]
            elif split_set == "test":
                self.names = all_names[val_end:]
        self.pc_names = [p.replace('test_sdf','pc_normal_ins').replace('.npz','.npy') for p in self.names]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):

        path = self.names[idx]
        pc_path = self.pc_names[idx]

        data = np.load(path)
        
        sampled_points = []
        if self.num_near > 0 and 'near_points' in data:
            near_points = data['near_points']
            if len(near_points) > 0:
                near_indices = np.random.choice(len(near_points), self.num_near, replace=len(near_points) < self.num_near)
                sampled_points.append(near_points[near_indices])

        if self.num_space > 0 and 'space_points' in data:
            space_points = data['space_points']
            if len(space_points) > 0:
                space_indices = np.random.choice(len(space_points), self.num_space, replace=len(space_points) < self.num_space)
                sampled_points.append(space_points[space_indices])
        
        if not sampled_points:
            raw = np.zeros((0, 5), dtype=np.float32)
        else:
            raw = np.concatenate(sampled_points, axis=0)

        pc_raw = np.load(pc_path)

        selected_input_idx = np.random.choice(len(pc_raw), 8192)
        pc_raw = pc_raw[selected_input_idx]

        pc_xyz = pc_raw[:,:3]
        pc_normal = pc_raw[:,3:6]

        pc_ins = pc_raw[:,6]
 
        if self.num_surface > 0:
            surface_indices = np.random.choice(len(pc_xyz), self.num_surface, replace=len(pc_xyz) < self.num_surface)
            surface_points_data = pc_raw[surface_indices]
            surface_xyz = surface_points_data[:, :3]
            surface_sdf = np.zeros(len(surface_points_data))
            surface_ins = surface_points_data[:, 6]
            surface_raw = np.concatenate([surface_xyz, surface_sdf[:,None], surface_ins[:,None]], axis=1)
            raw = np.concatenate([surface_raw, raw], axis=0)
 
        query = raw[:,:3]
        sdf = raw[:,3]
        ins = raw[:,4]

        combined_xyz = np.concatenate([pc_xyz, query], axis=0)
        min_bound = combined_xyz.min(axis=0)
        max_bound = combined_xyz.max(axis=0)
        center = (min_bound + max_bound) / 2.0
        scale = (max_bound - min_bound).max() / 2.0

        pc_xyz = (pc_xyz - center) / scale
        query = (query - center) / scale
        sdf = sdf / scale

        ret_dict = {
            'pc':{
                'xyz':pc_xyz.astype(np.float32),
                'normal':pc_normal.astype(np.float32),
                'ins':pc_ins.astype(np.float32),
            },
            'query':{
                'xyz':query.astype(np.float32),
                'sdf':sdf.astype(np.float32),
                'ins':ins.astype(np.float32)
            }
        }
 
        return ret_dict


if __name__ == '__main__':
    import pyviz3d.visualizer as vis
    d_config = SDFDatasetConfig()
    dataset = SDFDataset(d_config, split_set='all', use_color=True, use_height=True)
    
    # Get a random sample
    import random
    idx = random.randint(0, len(dataset)-1)
    data = dataset[idx]

    pc_xyz = data['pc']['xyz']
    pc_ins = data['pc']['ins']
    query_xyz = data['query']['xyz']
    query_sdf = data['query']['sdf']

    ic(pc_xyz.shape, pc_xyz.min(axis=0), pc_xyz.max(axis=0))
    ic(query_xyz.shape, query_xyz.min(axis=0), query_xyz.max(axis=0))
    ic(query_sdf.shape, query_sdf.min(), query_sdf.max())
    
    # Use a color map to visualize SDF values
    # Normalize SDF values to [0, 1] for coloring
    sdf_min, sdf_max = query_sdf.min(), query_sdf.max()
    if sdf_max > sdf_min:
        sdf_normalized = (query_sdf - sdf_min) / (sdf_max - sdf_min)
    else:
        sdf_normalized = np.zeros_like(query_sdf)

    # Blue (inside) to Red (outside)
    colors = np.zeros((len(sdf_normalized), 3))
    colors[:, 0] = sdf_normalized * 255  # Red channel
    colors[:, 2] = (1 - sdf_normalized) * 255  # Blue channel
    colors = colors.astype(np.uint8)

    # Generate instance colors for PC
    unique_ins = np.unique(pc_ins)
    ins_colors = {ins: np.random.randint(0, 256, 3) for ins in unique_ins}
    pc_colors = np.array([ins_colors[ins] for ins in pc_ins])

    v = vis.Visualizer()
    v.add_points("PC", pc_xyz, colors=pc_colors, point_size=15, visible=True)
    v.add_points("Query SDF", query_xyz, colors=colors, point_size=15, visible=True)
    
    # Save the visualization to an HTML file
    output_filename = "sdf_data_visualization.html"
    v.save(output_filename)
    print(f"Visualization saved to {output_filename}")