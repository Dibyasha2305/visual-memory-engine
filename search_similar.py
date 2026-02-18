import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models, datasets, transforms

# transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

# dataset
dataset = datasets.FashionMNIST(
    root="../data",
    train=True,
    download=True,
    transform=transform
)

# model
model = models.resnet18(pretrained=True)
feature_extractor = torch.nn.Sequential(*list(model.children())[:-1])
feature_extractor.eval()

# load embeddings (recompute small set for simplicity)
embeddings = []
images = []

for i in range(500):
    img, _ = dataset[i]
    images.append(img.permute(1, 2, 0).numpy())


    img = img.unsqueeze(0)
    with torch.no_grad():
        feat = feature_extractor(img)

    embeddings.append(feat.squeeze().numpy())

embeddings = np.array(embeddings)

# choose query image
query_idx = 10
query_vec = embeddings[query_idx]

# compute distances
dists = np.linalg.norm(embeddings - query_vec, axis=1)

# nearest indices
nearest = np.argsort(dists)[1:6]

# plot
plt.figure(figsize=(10, 3))

plt.subplot(1, 6, 1)
plt.imshow(images[query_idx], cmap="gray")
plt.title("Query")
plt.axis("off")

for i, idx in enumerate(nearest):
    plt.subplot(1, 6, i + 2)
    plt.imshow(images[idx], cmap="gray")
    plt.title("Similar")
    plt.axis("off")
plt.savefig("../results/similarity_example.png", bbox_inches="tight")

plt.show()
