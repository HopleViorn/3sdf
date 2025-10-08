import numpy as np
import os
import matplotlib.pyplot as plt

# 写一个数据结构
class Primitve():
    def __init__(self, id):
        self.id = id

    def point_dis(self, p):
        raise NotImplementedError

# 表示空间矩形的面片基元
class Quad(Primitve):
    def __init__(self, id, center, normal, x_axis, x_range, y_range):
        super().__init__(id)
        self.center = np.array(center)
        self.normal = np.array(normal) / np.linalg.norm(normal)
        self.x_axis = np.array(x_axis) / np.linalg.norm(x_axis)
        self.y_axis = np.cross(self.normal, self.x_axis)
        self.x_range = x_range
        self.y_range = y_range

    # 计算点p到矩形的欧几里得距离（考虑边界，并非平面）
    def point_dis(self, p, sdf=False):
        p = np.array(p)
        dp = p - self.center
        
        # Project p onto the plane of the quad
        dist_plane = np.dot(dp, self.normal)
        p_proj = p - dist_plane * self.normal
        
        # Find coordinates of the projected point in the quad's local frame
        dp_proj = p_proj - self.center
        x_coord = np.dot(dp_proj, self.x_axis)
        y_coord = np.dot(dp_proj, self.y_axis)
        
        # Clamp coordinates to the quad's boundaries
        clamped_x = np.clip(x_coord, -self.x_range, self.x_range)
        clamped_y = np.clip(y_coord, -self.y_range, self.y_range)
        
        # Find the closest point on the quad to p
        closest_point_on_quad = self.center + clamped_x * self.x_axis + clamped_y * self.y_axis
        
        vec = p - closest_point_on_quad
        dist = np.linalg.norm(vec)
        if dist == 0:
            return 0, np.zeros(3)
        return dist, vec / dist

# 表示一个Edge（线段，选择合适的参数表达）
class Edge(Primitve):
    def __init__(self, id, p1, p2):
        super().__init__(id)
        self.p1 = np.array(p1)
        self.p2 = np.array(p2)

    # 计算点p到线段的欧几里得距离（考虑端点，并非无限长直线）
    def point_dis(self, p, sdf=False):
        p = np.array(p)
        line_vec = self.p2 - self.p1
        p_vec = p - self.p1
        line_len_sq = np.dot(line_vec, line_vec)
        if line_len_sq == 0.0:
            dist = np.linalg.norm(p_vec)
            if dist == 0:
                return 0, np.zeros(3)
            return dist, p_vec / dist
        t = np.dot(p_vec, line_vec) / line_len_sq
        t = np.clip(t, 0, 1)
        closest_point = self.p1 + t * line_vec
        vec = p - closest_point
        dist = np.linalg.norm(vec)
        if dist == 0:
            return 0, np.zeros(3)
        return dist, vec / dist

# 表示一个Node，（x,y,z)参数
class Node(Primitve):
    def __init__(self, id, pos):
        super().__init__(id)
        self.pos = np.array(pos)

    # 计算点p到node的欧几里得距离
    def point_dis(self, p, sdf=False):
        vec = np.array(p) - self.pos
        dist = np.linalg.norm(vec)
        if dist == 0:
            return 0, np.zeros(3)
        return dist, vec / dist


# 长方体，由矩形面片+Edge+Node组成
class Cuboid():
    def __init__(self, center, size):
        self.center = np.array(center)
        self.size = np.array(size)
        self.primitives = []
        self._create_cuboid()
        self.prim_to_color = self._map_primitives_to_colors()
        self.prim_id_to_idx = {prim.id: i for i, prim in enumerate(self.primitives)}


    def _create_cuboid(self):
        cx, cy, cz = self.center
        sx, sy, sz = self.size / 2.0
        
        # Nodes
        nodes = [
            Node('n1', [cx-sx, cy-sy, cz-sz]), Node('n2', [cx+sx, cy-sy, cz-sz]),
            Node('n3', [cx+sx, cy+sy, cz-sz]), Node('n4', [cx-sx, cy+sy, cz-sz]),
            Node('n5', [cx-sx, cy-sy, cz+sz]), Node('n6', [cx+sx, cy-sy, cz+sz]),
            Node('n7', [cx+sx, cy+sy, cz+sz]), Node('n8', [cx-sx, cy+sy, cz+sz])
        ]
        self.primitives.extend(nodes)

        # Edges
        edges = [
            Edge('e1', nodes[0].pos, nodes[1].pos), Edge('e2', nodes[1].pos, nodes[2].pos),
            Edge('e3', nodes[2].pos, nodes[3].pos), Edge('e4', nodes[3].pos, nodes[0].pos),
            Edge('e5', nodes[4].pos, nodes[5].pos), Edge('e6', nodes[5].pos, nodes[6].pos),
            Edge('e7', nodes[6].pos, nodes[7].pos), Edge('e8', nodes[7].pos, nodes[4].pos),
            Edge('e9', nodes[0].pos, nodes[4].pos), Edge('e10', nodes[1].pos, nodes[5].pos),
            Edge('e11', nodes[2].pos, nodes[6].pos), Edge('e12', nodes[3].pos, nodes[7].pos)
        ]
        self.primitives.extend(edges)

        # Quads
        quads = [
            Quad('q1', [cx, cy, cz-sz], [0,0,-1], [1,0,0], sx, sy), # bottom
            Quad('q2', [cx, cy, cz+sz], [0,0,1], [1,0,0], sx, sy), # top
            Quad('q3', [cx, cy-sy, cz], [0,-1,0], [1,0,0], sx, sz), # front
            Quad('q4', [cx, cy+sy, cz], [0,1,0], [1,0,0], sx, sz), # back
            Quad('q5', [cx-sx, cy, cz], [-1,0,0], [0,1,0], sy, sz), # left
            Quad('q6', [cx+sx, cy, cz], [1,0,0], [0,1,0], sy, sz)  # right
        ]
        self.primitives.extend(quads)

    def _map_primitives_to_colors(self):
        # Generate a unique color for each primitive
        cmap = plt.colormaps.get_cmap('viridis')
        colors = cmap(np.linspace(0, 1, len(self.primitives)))
        return {prim.id: colors[i] for i, prim in enumerate(self.primitives)}

    # 计算p到所有面片、Edge、Node中的最小值，并返回最小值所在基元的id
    def point_dis(self, p, sdf=False):
        min_dist = float('inf')
        min_id = None
        min_vec = np.zeros(3)
        
        # Define priority for tie-breaking
        priority = {Node: 1, Edge: 2, Quad: 3}
        min_priority = 4

        for prim in self.primitives:
            dist, vec = prim.point_dis(p, sdf=False) # For primitives, sdf is always false
            prim_type = type(prim)
            prim_priority = priority.get(prim_type, 4)

            if dist < min_dist:
                min_dist = dist
                min_id = prim.id
                min_priority = prim_priority
                min_vec = vec
            elif dist == min_dist:
                if prim_priority < min_priority:
                    min_id = prim.id
                    min_priority = prim_priority
                    min_vec = vec
        
        if sdf:
            p_local = np.array(p) - self.center
            half_size = self.size / 2.0
            is_inside = np.all(np.abs(p_local) <= half_size)
            if is_inside:
                min_dist *= -1
                    
        return min_dist, min_id, min_vec

    def surface_sampling(self, num_points):
        """
        Sample points uniformly from the surface of the cuboid.
        """
        quads = [prim for prim in self.primitives if isinstance(prim, Quad)]
        areas = [4 * quad.x_range * quad.y_range for quad in quads]
        total_area = sum(areas)
        
        points = []
        for i, quad in enumerate(quads):
            num_face_points = int(np.round(num_points * areas[i] / total_area))
            if num_face_points == 0:
                continue
            
            # Generate random points in the local 2D coordinate system of the quad
            rand_x = (np.random.rand(num_face_points) - 0.5) * 2 * quad.x_range
            rand_y = (np.random.rand(num_face_points) - 0.5) * 2 * quad.y_range
            
            # Convert to 3D coordinates
            face_points = quad.center + rand_x[:, np.newaxis] * quad.x_axis + rand_y[:, np.newaxis] * quad.y_axis
            points.append(face_points)
            
        return np.concatenate(points, axis=0)

    def save_sdf(self, resolution=50, output_dir='sdf_output'):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Define slices
        slices = {
            'xy': ('z', self.center[2]),
            'yz': ('x', self.center[0]),
            'xz': ('y', self.center[1])
        }

        for plane_name, (axis, value) in slices.items():
            # Create grid
            sx, sy, sz = self.size
            if plane_name == 'xy':
                x = np.linspace(self.center[0] - sx, self.center[0] + sx, resolution)
                y = np.linspace(self.center[1] - sy, self.center[1] + sy, resolution)
                xx, yy = np.meshgrid(x, y)
                zz = np.full_like(xx, value)
                points = np.stack([xx, yy, zz], axis=-1)
                u_axis, v_axis = 0, 1
            elif plane_name == 'yz':
                y = np.linspace(self.center[1] - sy, self.center[1] + sy, resolution)
                z = np.linspace(self.center[2] - sz, self.center[2] + sz, resolution)
                yy, zz = np.meshgrid(y, z)
                xx = np.full_like(yy, value)
                points = np.stack([xx, yy, zz], axis=-1)
                u_axis, v_axis = 1, 2
            else: # xz
                x = np.linspace(self.center[0] - sx, self.center[0] + sx, resolution)
                z = np.linspace(self.center[2] - sz, self.center[2] + sz, resolution)
                xx, zz = np.meshgrid(x, z)
                yy = np.full_like(xx, value)
                points = np.stack([xx, yy, zz], axis=-1)
                u_axis, v_axis = 0, 2

            # Calculate sdf values
            raw_results = [self.point_dis(p) for p in points.reshape(-1, 3)]
            
            # Separate the results into individual arrays
            prim_ids = np.array([res[1] for res in raw_results]).reshape(resolution, resolution)
            vectors = np.array([res[2] for res in raw_results]).reshape(resolution, resolution, 3)

            # Plot primitive IDs
            fig, ax = plt.subplots(figsize=(10, 10))
            prim_colors = np.array([[self.prim_to_color[pid] for pid in row] for row in prim_ids])
            ax.imshow(prim_colors, origin='lower', extent=[points[0,0,u_axis], points[-1,-1,u_axis], points[0,0,v_axis], points[-1,-1,v_axis]])
            ax.set_title(f'Primitive IDs on {plane_name.upper()} plane')
            ax.set_xlabel(plane_name[0])
            ax.set_ylabel(plane_name[1])
            plt.savefig(os.path.join(output_dir, f'sdf_primitives_{plane_name}.png'))
            plt.close(fig)

            # Plot direction vectors
            fig, ax = plt.subplots(figsize=(10, 10))
            u = vectors[:, :, u_axis]
            v = vectors[:, :, v_axis]
            colors = (np.arctan2(v, u) + np.pi) / (2 * np.pi) # Color by angle
            ax.quiver(points[:,:,u_axis], points[:,:,v_axis], u, v, colors, scale=resolution*1.5)
            ax.set_title(f'Direction Vectors on {plane_name.upper()} plane')
            ax.set_xlabel(plane_name[0])
            ax.set_ylabel(plane_name[1])
            ax.set_aspect('equal', adjustable='box')
            plt.savefig(os.path.join(output_dir, f'sdf_vectors_{plane_name}.png'))
            plt.close(fig)


if __name__=='__main__':
    # do some test
    cuboid = Cuboid(center=[0, 0, 0], size=[2, 4, 6])
    
    # Test point inside the cuboid
    p_inside = [0, 0, 0]
    dist, prim_id, vec = cuboid.point_dis(p_inside)
    print(f"Point: {p_inside}, Min Distance: {dist}, Primitive ID: {prim_id}, Direction Vec: {vec}")

    # Test point outside the cuboid, close to a face
    p_face = [2, 0, 0]
    dist, prim_id, vec = cuboid.point_dis(p_face)
    print(f"Point: {p_face}, Min Distance: {dist}, Primitive ID: {prim_id}, Direction Vec: {vec}")

    # Test point outside the cuboid, close to an edge
    p_edge = [1.5, 2.5, 0]
    dist, prim_id, vec = cuboid.point_dis(p_edge)
    print(f"Point: {p_edge}, Min Distance: {dist}, Primitive ID: {prim_id}, Direction Vec: {vec}")

    # Test point outside the cuboid, close to a node
    p_node = [1.5, 2.5, 3.5]
    dist, prim_id, vec = cuboid.point_dis(p_node)
    print(f"Point: {p_node}, Min Distance: {dist}, Primitive ID: {prim_id}, Direction Vec: {vec}")

    # Test point equidistant from a node and an edge
    p_tie = [1, 2, 4] # Equidistant to node n7 ([1,2,3]) and edge e11 (from [1,2,-3] to [1,2,3])
    dist, prim_id, vec = cuboid.point_dis(p_tie)
    print(f"Point: {p_tie}, Min Distance: {dist}, Primitive ID: {prim_id}, Direction Vec: {vec} (Tie Test)")

    # Generate and save SDF visualizations

    # Test surface sampling
    sampled_points = cuboid.surface_sampling(1000)
    print(f"\nSampled {len(sampled_points)} points from the surface.")
    # Optional: Save sampled points to a file for visualization
    # np.savetxt("sampled_points.txt", sampled_points)
    
    cuboid.save_sdf()
    print("\nSDF visualization images saved to 'sdf_output' directory.")
