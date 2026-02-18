import torch
from torchvision import models, datasets, transforms
from tqdm import tqdm
import numpy as np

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

embeddings = []
labels = []

# process subset (first 2000 for speed)
for i in tqdm(range(2000)):
    img, label = dataset[i]
    img = img.unsqueeze(0)

    with torch.no_grad():
        feat = feature_extractor(img)

    feat = feat.squeeze().numpy()  # 512 vector

    embeddings.append(feat)
    labels.append(label)

embeddings = np.array(embeddings)
labels = np.array(labels)

print("Embeddings shape:", embeddings.shape)
print("Labels shape:", labels.shape)
