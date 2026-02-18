import torch
from torchvision import models, datasets, transforms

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

# load pretrained ResNet18
model = models.resnet18(pretrained=True)

# remove final classification layer
feature_extractor = torch.nn.Sequential(*list(model.children())[:-1])
feature_extractor.eval()

# get one image
img, _ = dataset[0]
img = img.unsqueeze(0)  # add batch dim

# extract feature
with torch.no_grad():
    feature = feature_extractor(img)

print("Feature shape:", feature.shape)
