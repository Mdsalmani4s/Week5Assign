# ============================================================
# Step 5: Image Gradients – Saliency Maps & Class Predictions
# Commit message: "Generated saliency maps for image visualization"
# Outputs: saliency_map.png, confusion_matrix.png, metrics_table.png
# ============================================================

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import os

os.makedirs("outputs", exist_ok=True)

# ── ImageNet class index → readable name mapping (first 10 for CIFAR proxy) ──
CIFAR_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                 'dog', 'frog', 'horse', 'ship', 'truck']

# ── 1. Load pretrained ResNet18 ──────────────────────────────
device = torch.device("cpu")
resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
# Replace final layer to classify 10 CIFAR classes
resnet.fc = nn.Linear(resnet.fc.in_features, 10)
nn.init.xavier_uniform_(resnet.fc.weight)   # random head (demo only)
resnet.to(device).eval()

# ── 2. Prepare data ──────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
loader  = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False)

# ── 3. Compute saliency map for one image ───────────────────
img_tensor, true_label = dataset[3]   # pick index 3 for a cat
img_input = img_tensor.unsqueeze(0).to(device).requires_grad_(True)
output = resnet(img_input)
class_idx = torch.argmax(output)
output[0, class_idx].backward()

saliency = img_input.grad.data.abs().squeeze()          # (3, H, W)
saliency_map = saliency.max(dim=0)[0].numpy()           # max across channels

# ── 4. Plot & save saliency map ──────────────────────────────
mean = np.array([0.485, 0.456, 0.406])
std  = np.array([0.229, 0.224, 0.225])
raw  = img_tensor.permute(1, 2, 0).numpy()
original = np.clip(raw * std + mean, 0, 1)

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].imshow(original)
axes[0].set_title(f"Original\n(True: {CIFAR_CLASSES[true_label]})", fontsize=11)
axes[0].axis("off")
axes[1].imshow(saliency_map, cmap="hot")
axes[1].set_title(f"Saliency Map\n(Pred: {CIFAR_CLASSES[class_idx]})", fontsize=11)
axes[1].axis("off")
plt.suptitle("ResNet18 Gradient Saliency", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/saliency_map.png", dpi=150, bbox_inches="tight")
print("Saved → outputs/saliency_map.png")
plt.close()

# ── 5. Predict on 200 samples for confusion matrix ──────────
all_preds, all_labels = [], []
count = 0
with torch.no_grad():
    for imgs, labels in loader:
        preds = resnet(imgs.to(device)).argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        count += len(labels)
        if count >= 200:
            break

all_preds  = all_preds[:200]
all_labels = all_labels[:200]

# ── 6. Confusion Matrix plot ─────────────────────────────────
cm = confusion_matrix(all_labels, all_preds, labels=list(range(10)))
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xticklabels(CIFAR_CLASSES, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(CIFAR_CLASSES, fontsize=9)
ax.set_xlabel("Predicted", fontsize=11)
ax.set_ylabel("True", fontsize=11)
ax.set_title("Confusion Matrix – ResNet18 on CIFAR-10\n(Demo: random classifier head)", fontsize=11)
for i in range(10):
    for j in range(10):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() * 0.5 else "black", fontsize=8)
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=150, bbox_inches="tight")
print("Saved → outputs/confusion_matrix.png")
plt.close()

# ── 7. Per-class metrics table ───────────────────────────────
report = classification_report(all_labels, all_preds,
                                target_names=CIFAR_CLASSES,
                                output_dict=True, zero_division=0)
row_labels = CIFAR_CLASSES
cols  = ["precision", "recall", "f1-score", "support"]
table = [[f"{report[c][k]:.2f}" if k != "support" else str(int(report[c][k]))
          for k in cols] for c in row_labels]

fig, ax = plt.subplots(figsize=(8, 4))
ax.axis("off")
t = ax.table(cellText=table,
             rowLabels=row_labels,
             colLabels=["Precision", "Recall", "F1-Score", "Support"],
             cellLoc="center", loc="center")
t.auto_set_font_size(False)
t.set_fontsize(10)
t.scale(1.2, 1.5)
ax.set_title("Per-Class Classification Metrics", fontsize=13, fontweight="bold", pad=16)
plt.tight_layout()
plt.savefig("outputs/metrics_table.png", dpi=150, bbox_inches="tight")
print("Saved → outputs/metrics_table.png")
plt.close()

print("\nAll gradient/visualization outputs saved to outputs/")