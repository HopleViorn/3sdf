import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
from torch.utils.data import Dataset
import numpy as np
from .test_geometry import Cuboid

class CuboidSDFDataset(Dataset):
    """
    A dataset that generates SDF samples from a cuboid geometry.
    """
    def __init__(self, num_samples, n_surface=1000, n_near=500, n_vol=500, noise_std=0.05):
        self.num_samples = num_samples
        self.n_surface = n_surface
        self.n_near = n_near
        self.n_vol = n_vol
        self.noise_std = noise_std

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        """
        Returns a single data point for a randomly generated, oriented, and normalized cuboid.
        """
        # 1. Generate random size and normalize
        size = np.random.uniform(0.5, 1.5, 3)
        size /= np.max(size) # Normalize so longest side is 1
        
        # 2. Create cuboid at origin
        cuboid = Cuboid(center=[0, 0, 0], size=size)

        # 3. Sample a large number of points initially
        initial_surface_points = cuboid.surface_sampling(self.n_surface)

        # 4. Add Gaussian noise to get near-surface points
        noise = np.random.normal(0, self.noise_std, initial_surface_points.shape)
        initial_near_points = initial_surface_points + noise

        # 5. Sample points in the volume
        initial_vol_points = np.random.uniform(-0.5, 0.5, (self.n_vol, 3))

        # 6. Resample to the target number of points
        surface_indices = np.random.choice(initial_surface_points.shape[0], self.n_surface)
        surface_points = initial_surface_points[surface_indices]

        near_indices = np.random.choice(initial_near_points.shape[0], self.n_near)
        near_points = initial_near_points[near_indices]

        vol_indices = np.random.choice(initial_vol_points.shape[0], self.n_vol)
        vol_points = initial_vol_points[vol_indices]

        # 7. Calculate SDF and primitive IDs
        near_results = [cuboid.point_dis(p, sdf = True) for p in near_points]
        near_sdf = np.array([res[0] for res in near_results])
        near_ids_str = [res[1] for res in near_results]
        
        vol_results = [cuboid.point_dis(p, sdf = True) for p in vol_points]
        vol_sdf = np.array([res[0] for res in vol_results])
        vol_ids_str = [res[1] for res in vol_results]

        # Convert string IDs to integer indices
        prim_id_to_idx = cuboid.prim_id_to_idx
        near_ids = np.array([prim_id_to_idx[id_str] for id_str in near_ids_str])
        vol_ids = np.array([prim_id_to_idx[id_str] for id_str in vol_ids_str])

        return {
            'surface_points': torch.from_numpy(surface_points).float(),
            'near_points': torch.from_numpy(near_points).float(),
            'near_sdf': torch.from_numpy(near_sdf).float(),
            'near_ids': torch.from_numpy(near_ids).long(),
            'vol_points': torch.from_numpy(vol_points).float(),
            'vol_sdf': torch.from_numpy(vol_sdf).float(),
            'vol_ids': torch.from_numpy(vol_ids).long()
        }

# test
if __name__ == '__main__':
    # Create an instance of the dataset
    dataset = CuboidSDFDataset(num_samples=10, n_surface=500, n_near=250, n_vol=250)
    
    print(f"Dataset length: {len(dataset)}")
    
    # Get a single sample
    sample = dataset[0]
    
    print("\nSample 0 shapes:")
    for key, value in sample.items():
        print(f"  {key}: {value.shape}")

    # Use a DataLoader to fetch a batch
    from torch.utils.data import DataLoader
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    batch = next(iter(dataloader))
    
    print("\nBatch of 4 shapes:")
    for key, value in batch.items():
        print(f"  {key}: {value.shape}")