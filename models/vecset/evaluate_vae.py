# Copyright (c) 2025, Biao Zhang.

import argparse
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from pathlib import Path
import matplotlib.pyplot as plt
import os
import trimesh

import utils.misc as misc
from models import autoencoder

def get_args_parser():
    parser = argparse.ArgumentParser('VecSetAutoEncoder Inference Example', add_help=False)
    parser.add_argument('--model', default='point_vec1024x32_dim1024_depth24_nb', type=str, metavar='MODEL',
                        help='Name of model to use')
    parser.add_argument('--point_cloud_size', default=81920, type=int,
                        help='input size')
    parser.add_argument('--device', default='cuda',
                        help='device to use for inference')
    parser.add_argument('--resume', default='/home/ljr/Hunyuan3D-2.1/RelatedWork/BrepGen/checkpoint-110.pth', 
                        help='resume from checkpoint')
    parser.add_argument('--pc', type=str, default=None,
                        help='Path to the input .ply point cloud file')
    parser.add_argument('--output_dir', default='./output_vis/',
                        help='path where to save visualization results')
    parser.add_argument('--chunk_size', default=512, type=int,
                        help='chunk size for prediction')
    return parser

def visualize_sdf_slices(model, latent_embedding, device, output_dir, resolution=512, chunk_size=10000):
    model.eval()
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    grid_coords = np.linspace(-1.1, 1.1, resolution)
    # Use 'xy' indexing for meshgrid to align with matplotlib's coordinate system
    x_coords, y_coords = np.meshgrid(grid_coords, grid_coords, indexing='xy')

    slice_definitions = {
        "xy": (x_coords, y_coords, np.full_like(x_coords, 0)),
        "yz": (np.full_like(x_coords, 0), x_coords, y_coords), # y becomes x, z becomes y for the grid
        "xz": (x_coords, np.full_like(x_coords, 0), y_coords)  # x becomes x, z becomes y for the grid
    }

    learned_representation = model.learn(latent_embedding)

    print(learned_representation.shape)

    for name, (slice_x, slice_y, slice_z) in slice_definitions.items():
        queries_np = np.stack([slice_x.ravel(), slice_y.ravel(), slice_z.ravel()], axis=-1)
        query_tensor = torch.from_numpy(queries_np).float().to(device).unsqueeze(0)
        query_tensor.requires_grad_(True)

        # Chunked prediction for SDF visualization
        num_points = query_tensor.shape[1]
        sdf_values_list = []
        
        for i in range(0, num_points, chunk_size):
            end_idx = min(i + chunk_size, num_points)
            chunk_queries = query_tensor[:, i:end_idx, :]
            chunk_sdf_values = model.decode(learned_representation, chunk_queries)
            sdf_values_list.append(chunk_sdf_values)
        
        # Concatenate all chunk outputs
        sdf_values_tensor = torch.cat(sdf_values_list, dim=1)
        
        # Calculate gradients
        sdf_grad = torch.autograd.grad(
            outputs=sdf_values_tensor.sum(),
            inputs=query_tensor,
            create_graph=False
        )[0].squeeze(0).cpu().numpy()

        sdf_values = sdf_values_tensor.squeeze().detach().cpu().numpy()
        sdf_grid = sdf_values.reshape(resolution, resolution)
        
        # Reshape gradients for visualization
        grad_x = sdf_grad[:, 0].reshape(resolution, resolution)
        grad_y = sdf_grad[:, 1].reshape(resolution, resolution)
        grad_z = sdf_grad[:, 2].reshape(resolution, resolution)

        # Select the two relevant gradient components for the current slice
        if name == "xy":
            grad_u, grad_v = grad_x, grad_y
        elif name == "yz":
            grad_u, grad_v = grad_y, grad_z
        elif name == "xz":
            grad_u, grad_v = grad_x, grad_z

        plt.figure(figsize=(10, 8))
        # Plot SDF heatmap
        plt.imshow(sdf_grid, cmap='viridis', origin='lower', extent=[-1.1, 1.1, -1.1, 1.1])
        plt.colorbar(label='SDF Value')
        
        # Plot zero-level set contour
        plt.contour(x_coords, y_coords, sdf_grid, levels=[0], colors='red', linewidths=2)

        # Plot gradient field (downsampled for clarity)
        skip = 8
        plt.quiver(x_coords[::skip, ::skip], y_coords[::skip, ::skip],
                   grad_u[::skip, ::skip], grad_v[::skip, ::skip],
                   color='white', scale=20.0)

        plt.title(f'SDF Slice - {name.upper()} plane with Zero-Level Set and Gradients')
        plt.xlabel(name[0])
        plt.ylabel(name[1])
        plt.axis('equal')
        plt.tight_layout()
        
        save_path = os.path.join(output_dir, f'sdf_slice_adv_{name}.png')
        plt.savefig(save_path)
        plt.close()
        print(f"Saved advanced SDF slice to {save_path}")

        # Create and save the gradient direction plot
        gradient_angle = np.arctan2(grad_v, grad_u)
        plt.figure(figsize=(10, 8))
        plt.imshow(gradient_angle, cmap='hsv', origin='lower', extent=[-1.1, 1.1, -1.1, 1.1])
        plt.colorbar(label='Gradient Angle (radians)')
        plt.contour(x_coords, y_coords, sdf_grid, levels=[0], colors='black', linewidths=2)
        plt.title(f'SDF Gradient Direction - {name.upper()} plane')
        plt.xlabel(name[0])
        plt.ylabel(name[1])
        plt.axis('equal')
        plt.tight_layout()

        grad_dir_save_path = os.path.join(output_dir, f'sdf_gradient_direction_{name}.png')
        plt.savefig(grad_dir_save_path)
        plt.close()
        print(f"Saved gradient direction plot to {grad_dir_save_path}")

        # Create and save the gradient magnitude plot
        gradient_magnitude = np.sqrt(grad_u**2 + grad_v**2)
        plt.figure(figsize=(10, 8))
        # Use a diverging colormap centered at 1.0
        plt.imshow(gradient_magnitude, cmap='coolwarm', origin='lower', extent=[-1.1, 1.1, -1.1, 1.1], vmin=0.8, vmax=1.2)
        plt.colorbar(label='Gradient Magnitude')
        plt.contour(x_coords, y_coords, sdf_grid, levels=[0], colors='black', linewidths=2)
        plt.title(f'SDF Gradient Magnitude - {name.upper()} plane')
        plt.xlabel(name[0])
        plt.ylabel(name[1])
        plt.axis('equal')
        plt.tight_layout()

        grad_mag_save_path = os.path.join(output_dir, f'sdf_gradient_magnitude_{name}.png')
        plt.savefig(grad_mag_save_path)
        plt.close()
        print(f"Saved gradient magnitude plot to {grad_mag_save_path}")

def main(args):
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    torch.manual_seed(0)
    np.random.seed(0)

    cudnn.benchmark = True

    # Build the model
    model = autoencoder.__dict__[args.model](pc_size=args.point_cloud_size)
    model.to(device)
    
    # Load the checkpoint
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        model_state_dict = checkpoint['model']
        # Remove `module.` prefix if saved from DDP
        if any(key.startswith('module.') for key in model_state_dict):
            model_state_dict = {k.replace('module.', ''): v for k, v in model_state_dict.items()}
        model.load_state_dict(model_state_dict)
        print(f"Resumed from checkpoint: {args.resume}")
    else:
        print("No checkpoint provided. Using randomly initialized model.")

    model.eval()

    if args.pc:
        print(f"Loading point cloud from {args.pc}")
        mesh = trimesh.load(args.pc)
        points = mesh.vertices
        
        # Normalize the point cloud using the specified method
        shifts = (points.max(axis=0) + points.min(axis=0)) / 2
        points = points - shifts
        distances = np.linalg.norm(points, axis=1)
        scale = 1 / np.max(distances)
        points *= scale
        
        # Resample to the required size
        if len(points) != args.point_cloud_size:
            print(f"Resampling point cloud from {len(points)} to {args.point_cloud_size} points")
            indices = np.random.choice(len(points), args.point_cloud_size, replace=len(points) < args.point_cloud_size)
            points = points[indices]
            
        example_point_cloud = torch.from_numpy(points).float().unsqueeze(0).to(device)
    else:
        print("No input point cloud file provided, using a random point cloud.")
        # Create a dummy point cloud as an example
        # Shape: (batch_size, num_points, 3)
        example_point_cloud = torch.randn(1, args.point_cloud_size, 3).to(device)
    
    print(f"Input point cloud shape: {example_point_cloud.shape}")

    # Create a dummy query tensor
    # Shape: (batch_size, num_query_points, 3)
    # example_queries = torch.randn(1, 10000, 3).to(device) # Using 10000 query points as an example
    # print(f"Input queries shape: {example_queries.shape}")

    with torch.no_grad():
        # 1. Encode the point cloud to get the latent embedding
        bottleneck = model.encode(example_point_cloud)
        latent_embedding = bottleneck['x']
        print(f"Generated latent embedding shape: {latent_embedding.shape}")

    #     # 2. Decode the latent embedding to get predictions for query points (with chunking)
        learned_representation = model.learn(latent_embedding)

        print(learned_representation.shape)

    #     # Chunked prediction
    #     chunk_size = args.chunk_size
    #     num_points = example_queries.shape[1]
    #     outputs = []
        
    #     for i in range(0, num_points, chunk_size):
    #         end_idx = min(i + chunk_size, num_points)
    #         chunk_queries = example_queries[:, i:end_idx, :]
    #         chunk_output = model.decode(learned_representation, chunk_queries)
    #         outputs.append(chunk_output)
        
    #     # Concatenate all chunk outputs
    #     output = torch.cat(outputs, dim=1)
        
        # print(f"Output shape for queries: {output.shape}")

    # The `latent_embedding` can be used for downstream tasks.
    # The `output` contains the predictions (e.g., SDF values) for the query points.

    # print("\nInference example finished.")
    # print(f"Latent embedding tensor (first 5 values): {latent_embedding.flatten()[:5]}")
    # print(f"Output tensor for first 5 query points: {output.flatten()[:5]}")

    # Visualize the SDF slices
    visualize_sdf_slices(model, latent_embedding, device, args.output_dir, chunk_size=args.chunk_size)


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    main(args)