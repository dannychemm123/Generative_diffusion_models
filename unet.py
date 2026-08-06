import math
import numpy as np
import torch
import torch.nn as nn

def get_timestep_embedding(timesteps, embedding_dim: int):
    """
    From Fairseq.
    Build sinusoidal embeddings.
    This matches the implementation in tensor2tensor, but differs slightly
    from the description in Section 3.5 of "Attention Is All You Need".
    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param embedding_dim: the dimension of the output.
    :return: an [N x embedding_dim] Tensor of positional embeddings.
    """
    assert len(timesteps.shape) == 1
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.type(torch.float32)[:,None]*emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:  # zero pad
        emb = torch.pad(emb,[[0,0],[0,1]])
    assert emb.shape == (timesteps.shape[0], embedding_dim), f"got {emb.shape}"
    return emb


class Downsample(nn.Module):
    def __init__(self,C):
        super(Downsample,self).__init__()
        self.conv = nn.Conv2d(C,C,3,stride=2,padding=1)

    def forward(self,x):
        B,C,H,W = x.shape
        x = self.conv(x)
        assert x.shape == (B,C,H//2,W//2)
        return x
    
class Upsample(nn.Module):
    def __init__(self,C):
        super(Upsample,self).__init__()
        self.conv = nn.Conv2d(C,C,3, stride=1,padding=1)

    def forward(self,x):
        B,C,H,W = x.shape
        x = nn.functional.interpolate(x,scale_factor=2,mode='nearest')
        x = self.conv(x)
        assert x.shape == (B,C,H*2,W*2)
        return x

class Nin(nn.Module):
    def __init__(self, in_dim, out_dim,scale = 1e-10):
        super(Nin,self).__init__()
        n = (in_dim*out_dim)/2
        limit  = np.sqrt(3*scale/n)
        self.w = torch.nn.Parameter(torch.zeros((in_dim, out_dim),dtype=torch.float32)).uniform_(-limit, limit)
        self.b = torch.nn.Parameter(torch.zeros((1,out_dim,1,1),dtype=torch.float32))

    def forward(self,x):
        return torch.einsum('bchw,cd->bdhw',x,self.w)+self.b
    

class ResNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout_rate= 0.1):
        super(ResNetBlock,self).__init__()
        self.conv1 = nn.Conv2d(in_ch,out_ch,3,stride=1,padding=1)
        self.dense = nn.Linear(512,out_ch)
        self.conv2 = nn.Conv2d(out_ch,out_ch,3,stride=1,padding=1)
        if not in_ch == out_ch:
            self.nin = Nin(in_ch,out_ch)
        
        self.dropout_rate = dropout_rate
        self.nonlinearity = torch.nn.SiLU()
    def forward(self,x,temb):
        h = self.nonlinearity(nn.functional.group_norm(x,num_groups=32))
        h = self.conv1(h)

        h+= self.dense(self.nonlinearity(temb))[:,:,None,None]
        h = self.nonlinearity(nn.functional.group_norm(h,num_groups=32))
        h = nn.functional.dropout(h,p=self.dropout_rate)
        h = self.conv2(h)

        if not (x.shape[1] == h.shape[1]):
            x = self.nin(x)
        assert x.shape == h.shape
        return x+h
    
class AttentionBlock(nn.Module):
    def __init__(self,ch):
        super(AttentionBlock,self).__init__()
        self.Q = Nin(ch,ch)
        self.K = Nin(ch,ch)
        self.V = Nin(ch,ch)
        self.ch = ch

        self.nin = Nin(ch,ch,scale=0.0)


    def forward(self,x):
        B,C,H,W = x.shape
        assert C == self.ch
        h = nn.functional.group_norm(x,num_groups=32)
        q = self.Q(h)
        k = self.K(h)
        v = self.V(h)

        q = q.reshape(B,C,H*W).permute(0,2,1)   # B,HW,C
        k = k.reshape(B,C,H*W)                  # B,C,HW
        v = v.reshape(B,C,H*W).permute(0,2,1)   # B,HW,C

        w = torch.einsum('bchw,bcHW->bhwHW',q,k)*(int(C)**(-0.5))
        w = torch.reshape(w,[B,W,H,H*W])
        w = nn.functional.softmax(w,dim=-1)
        w = torch.reshape(w,[B,H,W,H,W])
        h = torch.einsum('bhwHW,bcHW->bchw',w,v)
        h = self.nin(h)
        assert h.shape == x.shape
        return x+h  
    

class UNet(nn.Module):
    def __init__(self, ch=128, in_ch=1):
        super(UNet,self).__init__()
        self.ch = ch
        self.linear1 = nn.Linear(ch,ch*4)
        self.linear2 = nn.Linear(ch*4,ch*4)
        self.conv1 = nn.Conv2d(in_ch,ch,3,stride=1,padding=1)
        self.down = nn.ModuleList([ResNetBlock(ch,1*ch),
                                      ResNetBlock(1*ch,1*ch),
                                      Downsample(1*ch),
                                      ResNetBlock(1*ch,2*ch),
                                      AttentionBlock(2*ch),
                                      ResNetBlock(2*ch,2*ch),
                                      
                                      Downsample(2*ch),
                                      
                                      ResNetBlock(2*ch,2*ch),
                                      AttentionBlock(2*ch),
                                      Downsample(2*ch),
                                      ResNetBlock(2*ch,2*ch),
                                      
                                      ResNetBlock(2*ch,2*ch),
                                      Downsample(2*ch),
                                      ResNetBlock(2*ch,4*ch),
                                      ResNetBlock(4*ch,4*ch)])
        self.middle = nn.ModuleList([ResNetBlock(2*ch,2*ch),
                                        AttentionBlock(2*ch),
                                        ResNetBlock(2*ch,2*ch)])
        
        self.up = nn.ModuleList([ResNetBlock(4*ch,2*ch),
                                    ResNetBlock(4*ch,2*ch),
                                    ResNetBlock(4*ch,2*ch),
                                    Upsample(2*ch),
                                    ResNetBlock(4*ch,2*ch),
                                    ResNetBlock(4*ch,2*ch),
                                    ResNetBlock(4*ch,2*ch),
                                    Upsample(2*ch),
                                    ResNetBlock(4*ch, 2*ch),
                                    AttentionBlock(2*ch),
                                    ResNetBlock(4*ch,2*ch),
                                    AttentionBlock(2*ch),
                                    ResNetBlock(3*ch,2*ch),
                                    AttentionBlock(2*ch),
                                    Upsample(2*ch),
                                    ResNetBlock(3*ch,ch),
                                    ResNetBlock(2*ch,ch),
                                    ResNetBlock(2*ch,ch)])
        self.final_conv = nn.Conv2d(ch,in_ch,3,stride=1,padding=1)


    def forward(self,x,t):
        temb = get_timestep_embedding(t,self.ch)
        temb = torch.nn.functional.silu(self.linear1(temb))
        temb  = self.linear2(temb)
        assert temb.shape == (t.shape[0],self.ch*4)
        x1 = self.conv1(x)
        x2 = self.down[0](x1,temb)
        x3 = self.down[1](x2,temb)
        x4 = self.down[2](x3)
        x5 = self.down[3](x4,temb)
        x6 = self.down[4](x5)
        x7 = self.down[5](x6,temb)
        x8 = self.down[6](x7)
        x9 = self.down[7](x8)
        x10 = self.down[8](x9,temb)
        x11 = self.down[9](x10,temb)
        x12 = self.down[10](x11)
        x13 = self.down[11](x12,temb)
        x14 = self.down[12](x13,temb)
        # middle
        m1 = self.middle[0](x14,temb)
        m2 = self.middle[1](m1)
        m3 = self.middle[2](m2,temb) 
        # up
        u1 = self.up[0](torch.cat([u1,x14],dim=1),temb)
        u1 = self.up[1](torch.cat([u1,x13],dim=1),temb)
        u1 = self.up[2](torch.cat([u1,x12],dim=1),temb)
        u1 = self.up[3](u1)
        u1 = self.up[4](torch.cat([u1,x11],dim=1),temb)
        u1 = self.up[5](torch.cat([u1,x10],dim=1),temb)
        u1 = self.up[6](torch.cat([u1,x9],dim=1),temb)
        u1 = self.up[7](u1)
        u1 = self.up[8](torch.cat([u1,x8],dim=1),temb)
        u1 = self.up[9](u1)
        u1 = self.up[10](torch.cat([u1,x7],dim=1),temb)
        u1 = self.up[11](u1)
        u1 = self.up[12](torch.cat([u1,x6],dim=1),temb)
        u1 = self.up[13](u1)
        u1 = self.up[14](u1)
        u1 = self.up[15](torch.cat([u1,x5],dim=1),temb)
        u1 = self.up[16](torch.cat([u1,x4],dim=1),temb)
        u1 = self.up[17](torch.cat([u1,x3],dim=1),temb)

        out = nn.functional.silu(nn.functional.group_norm(u1,num_groups=32))
        out = self.final_conv(out)
        return out
