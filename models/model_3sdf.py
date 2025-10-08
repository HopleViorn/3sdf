# Copyright (c) Facebook, Inc. and its affiliates.
import math
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from third_party.pointnet2.pointnet2_modules import PointnetSAModuleVotes
from third_party.pointnet2.pointnet2_utils import furthest_point_sample
from utils.pc_util import scale_points, shift_scale_points

from models.helpers import GenericMLP
from models.position_embedding import PositionEmbeddingCoordsSine
from models.transformer import (MaskedTransformerEncoder, TransformerDecoder,
                                TransformerDecoderLayer, TransformerEncoder,
                                TransformerEncoderLayer)

from icecream import ic

class PointEmbed(nn.Module):
    def __init__(self, hidden_dim=48, dim=128):
        super().__init__()

        assert hidden_dim % 6 == 0

        self.embedding_dim = hidden_dim
        e = torch.pow(2, torch.arange(self.embedding_dim // 6)).float() * np.pi
        e = torch.stack([
            torch.cat([e, torch.zeros(self.embedding_dim // 6),
                        torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6), e,
                        torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6),
                        torch.zeros(self.embedding_dim // 6), e]),
        ])
        self.register_buffer('basis', e)  # 3 x 16

        self.mlp = nn.Linear(self.embedding_dim+3, dim)

    @staticmethod
    def embed(input, basis):
        projections = torch.einsum(
            'bnd,de->bne', input, basis)
        embeddings = torch.cat([projections.sin(), projections.cos()], dim=2)
        return embeddings
    
    def forward(self, input):
        # input: B x N x 3
        embed = self.mlp(torch.cat([self.embed(input, self.basis), input], dim=2)) # B x N x C
        return embed


class Criterion():
    def __init__(self):
        #weights
        pass

    def sdf_loss(self, pred, gt):
        gt_sdf = pred[:,:,0]
        loss = (pred - gt_sdf)**2
        pass

    def calc_loss(self, pred, gt):
        return self.surface_loss(pred, gt)
        pass

class Model3SDF(nn.Module):
    def __init__(
        self,
        pre_encoder, 
        criterion,
        num_queries=30,
        num_tokens_per_query=16,
        cond_dim=1024,
        embed_dim=768,
        num_heads=12, 
        num_encoder_layers=0, 
        num_decoder_layers=9
    ):
        super().__init__()
        self.pre_encoder = pre_encoder
        self.num_queries = num_queries
        self.num_tokens_per_query = num_tokens_per_query
        self.embed_dim = embed_dim
        self.criterion = criterion

        self.cond_mapper = nn.Linear(cond_dim, embed_dim)

        self.query_embed = nn.Embedding(num_queries * num_tokens_per_query, embed_dim)
        self.num_encoder_layers = num_encoder_layers

        if num_encoder_layers > 0:
            encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        decoder_layer = nn.TransformerDecoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.point_embed = PointEmbed(dim = self.embed_dim)

        self.sdf_cross_attn = nn.MultiheadAttention(self.embed_dim, num_heads, batch_first=True)
        self.sdf_head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, 1)
        )
        nn.init.zeros_(self.sdf_head[1].weight)
        nn.init.zeros_(self.sdf_head[1].bias)

    def forward(self, inputs):
        input = inputs['pc']
        point_clouds = input["xyz"]

        bottleneck, sample_pc = self.pre_encoder.encode(point_clouds, return_sample=True)

        features = self.pre_encoder.decode(bottleneck)

        bs = bottleneck.shape[0]
        
        # Condition processing
        condition_embed = self.cond_mapper(features)
        if self.num_encoder_layers > 0:
            memory = self.transformer_encoder(condition_embed)
        else:
            memory = condition_embed

        query_embed = self.query_embed.weight.unsqueeze(0).repeat(bs, 1, 1)

        
        # Decoder
        hs = self.transformer_decoder(query_embed, memory)
        #(bs, n_q * n_t, dim)

        hs = hs.reshape(bs, self.num_queries, self.num_tokens_per_query, self.embed_dim)
        #(bs, n_q , n_t, dim)

        query = inputs['query']
        query_xyz = query['xyz']
        query_gt =torch.cat([query['sdf'].unsqueeze(2), query['ins'].unsqueeze(2)], dim = 2)
        query_embed = self.point_embed(query_xyz)

        return_dict = {}
        sdfs = []
        for i in range(self.num_queries):
            token_q = hs[:,i,:,:].squeeze()
            pred_logits, _ = self.sdf_cross_attn(query_embed, token_q, token_q)
            pred = self.sdf_head(pred_logits).squeeze(-1)
            sdfs.append(pred)
            # (bs, n_queries)

        sdfs = torch.stack(sdfs, dim=1)
        # sdfs: (bs, n_pred, n_points)

        return_dict['outputs'] = {}
        return_dict['outputs']['pred_sdfs'] = sdfs

        return return_dict

        #cost_matrix: bs x n_queries x n_gt
        #bs x n_queries x n_gt
        #bs x n_queries(token_per_query) x sum ins_points
        #bs x cost_i_j = corss_attn(tokens_i, ins_points_j)

        # return outputs_coord

from .vae_models import ShapeVAE

def build_3sdf(args, dataset_config):
    pre_encoder = ShapeVAE('vecset')
    criterion = Criterion()
    model = Model3SDF(
        pre_encoder,
        criterion,
    )
    return model, None
