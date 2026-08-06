import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm
from unet import UNet
from keras.datasets.mnist import load_data
import numpy as np


(trainX, trainy), (testX, testy) = load_data()
trainX = np.float32(trainX)/255.0
testX = np.float32(testX)/255.0

def sample_batch(batch_size,device):
    indices = torch.randperm(trainX.shape[0])[:batch_size]
    data = torch.from_numpy(trainX[indices]).unsqueeze(1).to(device)
    return torch.nn.functional.interpolate(data,32)


class DiffusionModel(nn.Module):
    def __init__(self,T:int,model:nn.Module,device:str):
        self.T = T
        self.function_approximator = model.to(device)
        self.device = device

        self.beta = torch.linspace(1e-4,0.02,T).to(device)
        self.alpha = 1. - self.beta
        self.alpha_bar = torch.cumprod(self.alpha,dim=0)

    def training(self,batch_size,optimizer):
        """Algorithm 1 in the Denoising Diffusion Probabilistic Models paper"""
        x0 = sample_batch(batch_size,self.device)
        t = torch.randint(1,self.T+1,(batch_size,),device=self.device)

        eps = torch.randn_like(x0)
        alpha_bar_t = self.alpha_bar[t-1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        eps_predicted = self.function_approximator(torch.sqrt(alpha_bar_t)*x0+torch.sqrt(1-alpha_bar_t)*eps,t-1)
        loss = nn.functional.mse_loss(eps_predicted,eps)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()
    
    @torch.no_grad()
    def sampling(self,n_samples = 1,image_channels =1, image_size = (32,32),use_tqdm = True):
        x = torch.randn((n_samples,image_channels,image_size[0],image_size[1]),device=self.device)
        progress_bar = tqdm if use_tqdm else lambda x: x
        for t in progress_bar(range(self.T,0,-1)):
            z = torch.randn_like(x) if t>1 else torch.zeros_like(x)
            t = torch.ones(n_samples,dtype=torch.long,device=self.device)*t
            beta_t = self.beta[t-1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            alpha_t = self.alpha[t-1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            alpha_bar_t = self.alpha_bar[t-1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            mean = 1/torch.sqrt(alpha_t)*(x-torch.sqrt(1-alpha_bar_t)*self.function_approximator(x,t-1))
            sigma = torch.sqrt(beta_t)
            x = mean + sigma*z
        return x
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 64
    model = UNet()
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-3)
    diffusion_model = DiffusionModel(T=1000,model=model,device=device)

    for epoch in tqdm(range(40000)):
        loss = diffusion_model.training(batch_size,optimizer)
    nb_images = 81
    samples = diffusion_model.sampling(n_samples=nb_images, use_tqdm=False)
    plt.figure(figsize=(8,8))
    for i in range(nb_images):
        plt.subplot(9,9,i+1)
        plt.imshow(samples[i].cpu().squeeze(), cmap='gray')
        plt.axis('off')
        plt.imshow(samples[i].squeeze().clip(0,1).data.cpu().numpy(), cmap='gray')
    plt.savefig("img/diffusion_samples.png",bbox_inches='tight')
         


