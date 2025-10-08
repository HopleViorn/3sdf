from ntpath import exists
import torch
import glob
import numpy as np
import argparse
import os
from tqdm import tqdm
from icecream import ic

def get_signed_distances_to_mesh(p, points, normals, instance_ids, batch_size=100000):
    """
    Calculates the signed distances from a set of points 'p' to a point cloud.
    This function is designed to be run on a CUDA-enabled GPU for performance.

    Args:
        p (torch.Tensor): A tensor of shape (M, 3) representing the M query points.
        points (torch.Tensor): A tensor of shape (N, 3) representing the point cloud coordinates.
        normals (torch.Tensor): A tensor of shape (N, 3) representing the normals for each point in the point cloud.
        instance_ids (torch.Tensor): A tensor of shape (N, 1) representing the instance ID for each point.
        batch_size (int): The maximum number of points to process at once.

    Returns:
        torch.Tensor: A tensor of shape (M, 8) containing:
                      [x, y, z, normal, signed_distance, instance_id]
                      - signed_distance: The signed Euclidean distance to the nearest point.
                      - instance_id: The instance ID of the nearest point.
                      - x, y, z: The coordinates of the query point.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This function requires a GPU.")

    device = points.device
    p = p.to(device)
    
    num_points = p.shape[0]
    all_results = []

    for i in range(0, num_points, batch_size):
        batch_p = p[i:i+batch_size]
        
        # Expand dimensions for broadcasting: p becomes (M, 1, 3) and points becomes (1, N, 3)
        p_expanded = batch_p.unsqueeze(1)
        points_expanded = points.unsqueeze(0)

        # Calculate squared Euclidean distances
        dist_sq = torch.sum((p_expanded - points_expanded) ** 2, dim=2)

        # Find the nearest neighbor for each query point
        min_dist_sq, min_indices = torch.min(dist_sq, dim=1)
        
        # Get the actual distances
        distances = torch.sqrt(min_dist_sq)

        # Get the normals and instance IDs of the nearest neighbors
        nearest_normals = normals[min_indices]
        nearest_instance_ids = instance_ids[min_indices]

        # Get the vectors from the nearest points in the cloud to the query points
        vec_to_p = batch_p - points[min_indices]

        # Calculate the sign of the distance
        dot_product = torch.sum(vec_to_p * nearest_normals, dim=1)
        signs = torch.sign(dot_product)
        # Ensure sign is never zero, default to positive (outside)
        signs[signs == 0] = 1

        # Apply the sign to the distance
        signed_distances = distances * signs

        # Combine results
        batch_results = torch.cat([
            batch_p,
            signed_distances.unsqueeze(1),
            nearest_instance_ids,
        ], dim=1)
        all_results.append(batch_results)

    return torch.cat(all_results, dim=0)

def process_file(npy_file_path, output_dir, num_surface, num_near, num_space, batch_size):
    """
    Processes a single .npy file to generate signed distance samples.
    """
    try:
        data = np.load(npy_file_path)
    except Exception as e:
        print(f"Error loading {npy_file_path}: {e}")
        return

    # Ensure data has the correct shape
    if data.ndim != 2 or data.shape[1] != 7:
        print(f"Skipping {npy_file_path}: incorrect shape {data.shape}. Expected (N, 7).")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    point_cloud_data = torch.from_numpy(data).float().to(device)
    
    points = point_cloud_data[:, :3]
    normals = point_cloud_data[:, 3:6]
    instance_ids = point_cloud_data[:, 6].unsqueeze(1)

    # Normalize normals just in case
    normals = torch.nn.functional.normalize(normals, p=2, dim=1)

    # Define the bounding box for sampling
    min_coords, _ = torch.min(points, dim=0)
    max_coords, _ = torch.max(points, dim=0)
    
    # Add a small padding to the bounding box
    padding = (max_coords - min_coords).max() * 0.1
    min_coords -= padding
    max_coords += padding

    # --- New Sampling Strategy ---
    # --- New Sampling Strategy ---
    all_sample_points = []
    
    # 2. Near-surface sampling
    if num_near > 0:
        # Sample points from surface and add Gaussian noise
        perm = torch.randperm(points.size(0))
        idx = perm[:num_near]
        near_surface_samples = points[idx]
        
        # Define a small standard deviation for the noise
        noise_std = (max_coords - min_coords).mean() * 0.05
        noise = torch.randn_like(near_surface_samples) * noise_std
        all_sample_points.append(near_surface_samples + noise)

    # 3. Uniform space sampling
    if num_space > 0:
        space_samples = torch.rand(num_space, 3, device=device) * (max_coords - min_coords) + min_coords
        all_sample_points.append(space_samples)

    if not all_sample_points:
        print(f"Warning: No points sampled for {npy_file_path}. Check sampling numbers.")
        return

    sample_points = torch.cat(all_sample_points, dim=0)

    # Calculate signed distances for all points at once
    signed_distances = get_signed_distances_to_mesh(sample_points, points, normals, instance_ids, batch_size)

    # Split the results
    near_surface_points_signed_distance = None
    space_points_signed_distance = None
    current_idx = 0
    if num_near > 0:
        near_surface_points_signed_distance = signed_distances[current_idx:current_idx + num_near]
        current_idx += num_near
    if num_space > 0:
        space_points_signed_distance = signed_distances[current_idx:current_idx + num_space]

    # Save the result
    output_filename = os.path.splitext(os.path.basename(npy_file_path))[0] + '.npz'
    sub_dir = os.path.join(output_dir, output_filename[:4])
    os.makedirs(sub_dir, exist_ok=True)
    output_path = os.path.join(sub_dir, output_filename)

    save_dict = {
        'num_near': num_near,
        'num_space': num_space
    }
    if near_surface_points_signed_distance is not None:
        save_dict['near_points'] = near_surface_points_signed_distance.cpu().numpy()
    if space_points_signed_distance is not None:
        save_dict['space_points'] = space_points_signed_distance.cpu().numpy()

    np.savez(output_path, **save_dict)


def main():
    parser = argparse.ArgumentParser(description="Generate signed distance samples from point cloud .npy files.")
    parser.add_argument('target_dir', type=str, help='The target directory to scan for .npy files.')
    parser.add_argument('output_dir', type=str, help='The directory to save the processed files.')
    parser.add_argument('--num_surface', type=int, default=0, help='Number of points to sample on the surface.')
    parser.add_argument('--num_near', type=int, default=4096*4, help='Number of points to sample near the surface.')
    parser.add_argument('--num_space', type=int, default=4096*4, help='Number of points to sample uniformly in space.')
    parser.add_argument('--batch_size', type=int, default=4096, help='Batch size for SDF calculation.')
    
    args = parser.parse_args()

    if not os.path.isdir(args.target_dir):
        print(f"Error: Target directory not found at '{args.target_dir}'")
        return

    os.makedirs(args.output_dir, exist_ok=True)

    # Find all .npy files recursively
    file_paths = glob.glob(os.path.join(args.target_dir, '**', '*.npy'), recursive=True)

    if not file_paths:
        print(f"No .npy files found in '{args.target_dir}'")
        return
        
    print(f"Found {len(file_paths)} .npy files to process.")

    for file_path in tqdm(file_paths, desc="Processing files"):
        process_file(file_path, args.output_dir, args.num_surface, args.num_near, args.num_space, args.batch_size)

    print("Processing complete.")


if __name__ == '__main__':
    main()
