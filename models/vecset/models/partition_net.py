import torch
import torch.nn as nn

from .autoencoder import VecSetAutoEncoder

from icecream import ic

class PartitionNet(nn.Module):
    def __init__(
        self,
        vae: VecSetAutoEncoder
    ):
        super().__init__()
        self.vae=vae

    def forward(self, surface_pc, queries):
        # output = self.vae(surface_pc, queries)
        bottle_neck= self.vae.encode(surface_pc)['x'] #(1024,32)
        embeddings = self.vae.learn(bottle_neck) 
        # ic(embeddings.shape) #(1024,1024)
        output = self.vae.decode(embeddings, queries).squeeze(-1)
        return {'o': output}