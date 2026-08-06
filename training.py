import torch
import deepinv
from torchvision import transforms, datasets


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

batch_size = 32
image_size = 32

transform = transforms.Compose([
    transforms.Resize(image_size),
    transforms.ToTensor(),
    transforms.Normalize((0.0,), (1.0,))
])

train_loader = torch.utils.data.DataLoader(
    datasets.MNIST('./data', train=True, download=True, transform=transform),
    batch_size=batch_size, shuffle=True
)

lr = 1e-4
epochs = 100
model = deepinv.models.DiffUNet(in_channels=1,out_channels=1,pretrained=None).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=lr)
mse = deepinv.loss.MSE()

beta_start = 0.0001
beta_end = 0.02
num_diffusion_steps = 1000

betas = torch.linspace(beta_start, beta_end, num_diffusion_steps).to(device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for i, (data, _) in enumerate(train_loader):
        imgs = data.to(device)
        noise = torch.randn_like(imgs)
        t = torch.randint(0, num_diffusion_steps, (imgs.size(0),), device=device)

        noised_imgs = (
            sqrt_alphas_cumprod[t, None, None, None] * imgs +
            sqrt_one_minus_alphas_cumprod[t, None, None, None] * noise
        )
        optimizer.zero_grad()
        estimated_noise = model(noised_imgs, t, type_t="timestep")
        loss = mse(estimated_noise, noise).mean()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Print every 100 batches
        if (i + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Batch [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")
    
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{epochs}] completed. Average Loss: {avg_loss:.4f}")

torch.save(model.state_dict(), 'diffusion_model_mnist.pth',)
print("Training complete. Model saved as 'diffusion_model_mnist.pth'.")