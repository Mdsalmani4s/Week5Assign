# ============================================================
# Step 6: Neural Style Transfer (VGG19)
# Commit message: "Implemented neural style transfer"
# Uses two CIFAR-10 images as content + style
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
import os

os.makedirs("outputs", exist_ok=True)
device = torch.device("cpu")

# ── Helper: tensor ↔ image conversion ────────────────────────
mean = torch.tensor([0.485, 0.456, 0.406]).to(device)
std  = torch.tensor([0.229, 0.224, 0.225]).to(device)

def img_to_tensor(pil_img):
    t = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean.cpu(), std.cpu())
    ])
    return t(pil_img).unsqueeze(0).to(device)

def tensor_to_img(t):
    img = t.squeeze(0).detach().cpu()
    img = img * std.cpu().view(3,1,1) + mean.cpu().view(3,1,1)
    return np.clip(img.permute(1,2,0).numpy(), 0, 1)

# ── 1. Load content & style images from CIFAR-10 ────────────
dataset = datasets.CIFAR10(root="./data", train=False, download=True)
content_pil, _ = dataset[0]   # airplane (content)
style_pil,   _ = dataset[42]  # another class (style)

content = img_to_tensor(content_pil)
style   = img_to_tensor(style_pil)

# ── 2. Load VGG19 feature extractor ─────────────────────────
vgg    = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()
for p in vgg.parameters():
    p.requires_grad_(False)

# ── 3. Extract features at chosen layers ─────────────────────
CONTENT_LAYERS = {'21'}          # conv4_2
STYLE_LAYERS   = {'0','5','10','19','28'}  # conv1-5

def get_features(img, layers):
    feats = {}
    x = img
    for name, layer in vgg._modules.items():
        x = layer(x)
        if name in layers:
            feats[name] = x
    return feats

def gram(f):
    b, c, h, w = f.size()
    f = f.view(c, h * w)
    return torch.mm(f, f.t()) / (c * h * w)

# ── 4. Pre-compute target features ──────────────────────────
content_feats = get_features(content, CONTENT_LAYERS)
style_feats   = get_features(style,   STYLE_LAYERS)
style_grams   = {l: gram(style_feats[l]) for l in STYLE_LAYERS}

# ── 5. Optimise generated image (start from content) ─────────
generated = content.clone().requires_grad_(True)
optimizer = optim.Adam([generated], lr=0.05)

style_weight   = 1e6
content_weight = 1.0
n_steps        = 100          # keep short for assignment

losses = []
for step in range(n_steps):
    optimizer.zero_grad()

    gen_feats = get_features(generated, CONTENT_LAYERS | STYLE_LAYERS)

    # Content loss
    c_loss = torch.mean((gen_feats['21'] - content_feats['21']) ** 2)

    # Style loss
    s_loss = sum(torch.mean((gram(gen_feats[l]) - style_grams[l]) ** 2)
                 for l in STYLE_LAYERS)

    loss = content_weight * c_loss + style_weight * s_loss
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

    if (step + 1) % 20 == 0:
        print(f"Step {step+1}/{n_steps}  Loss: {loss.item():.2f}")

# ── 6. Plot and save style-transfer result ───────────────────
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
titles   = ["Content Image", "Style Image", "Stylised Output"]
tensors  = [content, style, generated]
for ax, title, t in zip(axes, titles, tensors):
    ax.imshow(tensor_to_img(t))
    ax.set_title(title, fontsize=12)
    ax.axis("off")
plt.suptitle("Neural Style Transfer (VGG19)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/style_transfer_result.png", dpi=150, bbox_inches="tight")
print("Saved → outputs/style_transfer_result.png")
plt.close()

# ── 7. Save loss curve ───────────────────────────────────────
plt.figure(figsize=(6, 3))
plt.plot(losses, color="steelblue")
plt.xlabel("Step"); plt.ylabel("Total Loss")
plt.title("Style Transfer Loss Curve")
plt.tight_layout()
plt.savefig("outputs/style_loss_curve.png", dpi=150, bbox_inches="tight")
print("Saved → outputs/style_loss_curve.png")
plt.close()