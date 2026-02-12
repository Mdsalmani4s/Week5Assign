# ============================================================
# Step 4: Attention-Based Image Captioning (ViT-GPT2)
# Commit message: "Implemented attention-based image captioning"
# ============================================================

import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
import os

# ── 1. Load ViT+GPT2 attention-based captioning model ───────
model     = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
processor = ViTImageProcessor.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
tokenizer = AutoTokenizer.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
model.eval()

# ── 2. Load several ImageNet-style images from CIFAR-10 ─────
transform = transforms.Compose([transforms.Resize((224, 224))])
dataset   = datasets.CIFAR10(root="./data", train=False, download=True,
                              transform=None)  # PIL images

# Pick 5 different class samples for variety
class_samples = {}
for img, lbl in dataset:
    if lbl not in class_samples:
        class_samples[lbl] = (img, lbl)
    if len(class_samples) == 5:
        break

classes  = dataset.classes
samples  = list(class_samples.values())

# ── 3. Generate captions for each sample ────────────────────
captions = []
for img_pil, lbl in samples:
    img_resized = img_pil.resize((224, 224))
    inputs  = processor(images=img_resized, return_tensors="pt")
    out     = model.generate(**inputs, max_new_tokens=50)
    caption = tokenizer.decode(out[0], skip_special_tokens=True)
    captions.append((img_resized, classes[lbl], caption))
    print(f"Label: {classes[lbl]:12s} | Caption: {caption}")

# ── 4. Save a multi-image grid (output for presentation) ────
fig, axes = plt.subplots(1, 5, figsize=(18, 4))
fig.suptitle("Attention-Based Captions (ViT-GPT2)", fontsize=13, fontweight="bold")
for ax, (img, lbl, cap) in zip(axes, captions):
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(f"True: {lbl}\n{cap}", fontsize=7, wrap=True)
plt.tight_layout()
os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/attention_captions_grid.png", dpi=150, bbox_inches="tight")
print("Saved → outputs/attention_captions_grid.png")
plt.close()