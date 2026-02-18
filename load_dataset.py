import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

# transform to tensor
transform = transforms.ToTensor()

# download Fashion-MNIST
dataset = datasets.FashionMNIST(
    root="../data",
    train=True,
    download=True,
    transform=transform
)

print("Dataset size:", len(dataset))

# show first 6 images
fig, axes = plt.subplots(1, 6, figsize=(12, 3))

for i in range(6):
    img, label = dataset[i]
    axes[i].imshow(img.squeeze(), cmap="gray")
    axes[i].set_title(label)
    axes[i].axis("off")

plt.show()
