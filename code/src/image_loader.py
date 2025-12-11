import torch
from torchvision.datasets import ImageFolder
import torch.utils.data as data
from torchvision import transforms
from PIL import Image

# Define image transformations for training and testing
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Create datasets and data loaders
train_dataset = ImageFolder(root='../archive/Training', transform=train_transforms)
test_dataset = ImageFolder(root='../archive/Testing', transform=test_transforms)

train_loader = data.DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
test_loader = data.DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)
