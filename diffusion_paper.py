import torch
import numpy as np
from torch import nn
from tqdm import tqdm
import torch.utils.data
from sklearn.datasets import make_swiss_roll
import matplotlib.pyplot as plt
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def sample_batch(size):
    x, _ = make_swiss_roll(size)
    return x[:, [0,2]]/10.0*np.array([1,-1])  # Normalize and flip y-axis

class MLP(nn.Module):
    def __init__(self,N=40,data_dim=2,hidden_dim=64):
        super(MLP,self).__init__()
        self.network_head = nn.Sequential(nn.Linear(data_dim,hidden_dim),nn.ReLU(),
                                          nn.Linear(hidden_dim,hidden_dim), nn.ReLU(),)
        self.network_tail = nn.ModuleList([nn.Sequential(nn.Linear(hidden_dim,hidden_dim),
                                                         nn.ReLU(),nn.Linear(hidden_dim,data_dim*2)) 
                                                 for _ in range(N)])
    def forward(self,x,t:int):
        h = self.network_head(x)
        return self.network_tail[t](h)
    
class DiffusionModel(nn.Module):
    def __init__(self,model:nn.Module, n_steps=40,device = device):
        super().__init__()
        self.model = model
        self.device = device

        betas = torch.linspace(-18, 10, n_steps)
        self.beta = torch.sigmoid(betas)*(3e-1-1e-5)+1e-5
        self.alpha = 1. - self.beta
        self.alpha_bar = torch.cumprod(self.alpha,dim=0)
        self.n_steps = n_steps
        self.sigma2 = self.beta
    
    def forward_process(self,x0,t):
        t = t-1
        beta_forward = self.beta[t]
        alpha_forward = self.alpha[t]
        alpha_cum_forward = self.alpha_bar[t]

        xt = x0*torch.sqrt(alpha_cum_forward)+torch.randn_like(x0)*torch.sqrt(1.-alpha_cum_forward)

        mu1_scl = torch.sqrt(alpha_cum_forward/alpha_forward)
        mu2_scl = 1. /torch.sqrt(alpha_forward)
        cov1  = 1.-alpha_cum_forward/alpha_forward
        cov2  = beta_forward/alpha_forward
        lam = 1./cov1+1./cov2
        mu = (x0*mu1_scl/(cov1)+xt*mu2_scl/(cov2))/lam
        sigma = torch.sqrt(1./lam)
        return mu, sigma, xt
    
    def reverse_process(self,xt,t):
        t = t-1
        if t==0: return None, None,xt
        mu,h = self.model(xt,t).chunk(2,dim=1)
        sigma = torch.sqrt(torch.exp(h))
        samples = mu + torch.randn_like(xt)*sigma
        return mu, sigma, samples
    
    def sample(self,size,device):
        noise = torch.randn((size,2)).to(device)
        samples = [noise]
        for t in range(self.n_steps):
            _,_,x = self.reverse_process(samples[-1],self.n_steps-t-1+1)
            samples.append(x)
        return samples 
    
def plot_samples(model):
    plt.figure(figsize=(12,8))
    x0 = sample_batch(5000)
    x20 = model.forward_process(torch.from_numpy(x0).to(device),20)[-1].data.cpu().numpy()
    x40 = model.forward_process(torch.from_numpy(x0).to(device),40)[-1].data.cpu().numpy()
    data = [x0,x20,x40]

    for i,t in enumerate([0,20,39]):
        plt.subplot(2,3,i+1)
        plt.scatter(data[i][:,0],data[i][:,1],s=1,alpha=0.1)
        plt.title(f"t={t}")
        plt.xlim([-2,2])
        plt.ylim([-2,2])
        plt.gca().set_aspect('equal', 'box')
        if t==0: plt.ylabel(r'$q(\mathbf{x}^{(0...T)})$', fontsize=16, rotation=0,labelpad=40)
        if t==0:plt.title(r'$t=0$', fontsize=16)
        if t==1:plt.title(r'$t=\frac{1}{2}$', fontsize=16)
        if t==2:plt.title(r'$t=T$', fontsize=16)
    samples = model.sample(5000,device)
    for i,t in enumerate([0,20,40]):
        plt.subplot(2,3,i+4)
        plt.scatter(samples[40 - t][:,0].data.cpu().numpy(),samples[40 - t][:,1].data.cpu().numpy(),s=1,alpha=0.1,color='orange')
        plt.xlim([-2,2])
        plt.ylim([-2,2])
        plt.gca().set_aspect('equal', 'box')
        if t==0: plt.ylabel(r'$p(\mathbf{x}^(T...0))$', fontsize=16, rotation=0,labelpad=40)
    plt.savefig(f"img/diffusion_process.png",bbox_inches='tight')
    plt.close()

def train(model,optimizer, n_epochs = 150000, batch_size = 64000):
    training_losses = []
    for _ in tqdm(range(n_epochs)):
        x0 = torch.from_numpy(sample_batch(batch_size)).float().to(device)
        t = np.random.randint(2,40+1)
        mu_posterior, sigma_posterior, xt = model.forward_process(x0,t)
        mu_model, sigma_model, _ = model.reverse_process(xt,t)

        KL = (torch.log(sigma_model-torch.log(sigma_posterior)) +
              (sigma_posterior**2 + (mu_posterior - mu_model)**2) / (2*sigma_model**2) - 0.5)
        loss = KL.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        training_losses.append(loss.item())

if __name__ == "__main__":
    model_mlp = MLP(hidden_dim=128).to(device)
    diffusion_model = DiffusionModel(model_mlp)
    optimizer = torch.optim.Adam(diffusion_model.parameters(), lr=1e-4)
    train(diffusion_model,optimizer)
    plot_samples(diffusion_model)

    