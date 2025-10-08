import torch
import torch.nn as nn
import sys,os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'hy3dshape'))
from .vecset.models import autoencoder as vecset_ae
# from hy3dshape.models.autoencoders import ShapeVAE as HYVAE

class ShapeVAE(nn.Module):
    def __init__(self, vae_encoder_type, device = None):
        super().__init__()
        self.encoder_type = vae_encoder_type
        self.device = device
        self.model = self._load_model()
        for param in self.get_encoder().parameters():
            param.requires_grad = False

    def _load_model(self):
        if self.encoder_type == 'vecset':
            print("Loading VecSetX VAE model...")
            model = vecset_ae.__dict__['point_vec1024x32_dim1024_depth24_nb'](pc_size=8192)
            checkpoint = torch.load('/home/ljr/Hunyuan3D-2.1/RelatedWork/BrepGen/checkpoint-110.pth', map_location='cpu')
            model_state_dict = checkpoint['model']
            if any(key.startswith('module.') for key in model_state_dict):
                model_state_dict = {k.replace('module.', ''): v for k, v in model_state_dict.items()}
            model.load_state_dict(model_state_dict)
            # model = model.to(self.device)
        elif self.encoder_type == 'hy3dshape':
            print("Loading hy3dshape ShapeVAE model...")
            model = HYVAE.from_pretrained(
                'tencent/Hunyuan3D-2.1',
                subfolder='hunyuan3d-vae-v2-1',
                dtype=torch.float16
            )
            model.pc_size = 8192
            model.sharpedge_size = 0
            model.encoder.pc_size = 8192
            model.encoder.sharpedge_size = 0
            model.encoder.downsample_ratio = 2
            # model = model.to(self.device)
        else:
            raise ValueError(f"Unknown VAE encoder type: {self.encoder_type}")

        return model

    def get_decoder(self):
        if self.encoder_type == 'vecset':
            return self.model.layers
        else:
            return self.model.decoder

    def get_encoder(self):
        if self.encoder_type == 'vecset':
            return self.model.cross_attend_blocks
        else:
            return self.model.decoder

    def get_embedding(self, point_cloud):
        # Encoder part should not compute gradients
        with torch.no_grad():
            if self.encoder_type == 'vecset':
                latent_embedding = self.model.encode(point_cloud)['x']
                condition = self.model.learn(latent_embedding)
                return condition
            elif self.encoder_type == 'hy3dshape':
                latents = self.model.encode(point_cloud, sample_posterior=True)
                condition = self.model.decode(latents)

        # Decoder part computes gradients

        return condition
    
    def encode(self, point_cloud, return_sample = False):
        with torch.no_grad():
            if self.encoder_type == 'vecset':
                latents = self.model.encode(point_cloud, return_sample)
                return latents
            elif self.encoder_type == 'hy3dshape':
                latents = self.model.encode(point_cloud, sample_posterior=True)
                return latents
    
    def forward(self, point_cloud):
        return self.get_embedding(point_cloud)

    def decode(self,latents):
        if self.encoder_type == 'vecset':
            features = self.model.learn(latents)
            return features
        elif self.encoder_type == 'hy3dshape':
            features = self.model.decode(latents)
            return features

    def calc_sdf(self, x, q):
        if self.encoder_type == 'vecset':
            features = self.model.decode(x, q)
            return features
        return None