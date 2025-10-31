import numpy as np
from torchvision import datasets, transforms

# Define a transform to normalise the data
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

# Load MNIST data
trainset = datasets.CIFAR10(root='src/data/CIFAR/', train=True, download=True, transform=transform)
testset = datasets.CIFAR10(root='src/data/CIFAR/', train=False, download=True, transform=transform)

train_images = trainset.data.transpose(0, 3, 1, 2).astype('float32') / 255.0  # Change shape to (50000, 3, 32, 32)
train_images = (train_images - 0.5) / 0.5  
train_labels = np.eye(10, dtype='float32')[trainset.targets]  # One-hot encode labels

test_images = testset.data.transpose(0, 3, 1, 2).astype('float32') / 255.0
test_images = (test_images - 0.5) / 0.5  
test_labels = np.eye(10, dtype='float32')[testset.targets]

# save to disk for reuse
np.save('src/data/CIFAR/train_images.npy', train_images)
np.save('src/data/CIFAR/train_labels.npy', train_labels)
np.save('src/data/CIFAR/test_images.npy', test_images)
np.save('src/data/CIFAR/test_labels.npy', test_labels)

print("Train images:", train_images.shape)
print("Train labels:", train_labels.shape) 
print("Test images:", test_images.shape)
print("Test labels:", test_labels.shape) 