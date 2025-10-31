import numpy as np
import time
from src.model.CNN import CNN
from src.model.ConvLayer import ConvLayer
from src.model.NN import NeuralNetwork

train_images = np.load('src/data/CIFAR/train_images.npy')  # Shape: (50000, 3, 32, 32)
train_labels = np.load('src/data/CIFAR/train_labels.npy')  # Shape: (50000, 10)

initialWeights = np.load("src/experimentation/CIFAR/CIFARinitialWeights.npz", allow_pickle=True)

numRuns = 5
epochs = 50
numKernals = 1
kernalSize = 4
kernalDepth = 3
stride = kernalSize
NNLayers = [64, 10]
learningRate = 0.002
batchSize = 32

transformations = ["normal", "sin", "linear", "sqrt", "sinusoidal"] 

epochsToTrack = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50]

existingResults = np.load("src/experimentation/CIFAR/CIFARResults.npz", allow_pickle=True)
allResults = existingResults['results'].item() # [transformation][run][epoch][metric]  metric = accuracy or loss or weightKernal

for transform in transformations:
    allResults[transform] = {}
    for run in range(1, numRuns + 1):
        allResults[transform][run] = {}

        conv = ConvLayer(numKernals=numKernals, kernalSize=kernalSize, kernalDepth=kernalDepth, stride=stride, transformationType=transform, sinFrequency=0.5, linearPositioningScale=0.2)
        nn = NeuralNetwork(NNLayers)
        cnn = CNN(batchSize)
        cnn.addLayers(conv)
        cnn.addLayers(nn)

        kernalWeights = initialWeights[f"{run}.cnn.weights"].copy()
        kernalBiases = initialWeights[f"{run}.cnn.biases"].copy()
        NNWeights = initialWeights[f"{run}.nn.weights"].copy()
        NNBiases = initialWeights[f"{run}.nn.biases"].copy()

        conv.kernalWeights = kernalWeights
        conv.kernalBiases = kernalBiases
        nn.weights = NNWeights
        nn.biases = NNBiases

        for epoch in range(1, epochs + 1):
            start = time.time()
            accuaracy, averageLoss = cnn.train(train_images, train_labels, learningRate)
            print(f"{transform}, run: {run}/{numRuns}, epoch: {epoch} / {epochs}, took: {(time.time() - start)} seconds, accuracy: {round(accuaracy,2)}%, average loss: {averageLoss}")

            if(epoch in epochsToTrack):
                allResults[transform][run][epoch] = {
                    "kernalWeights": conv.kernalWeights.copy(),
                    "loss": averageLoss,
                    "accuracy": accuaracy,
                }
            else:
                allResults[transform][run][epoch] = {
                    "loss": averageLoss,
                    "accuracy": accuaracy,
                }
    
    # Save after every transformation, just in case program crashes midway through
    np.savez("src/experimentation/CIFAR/CIFARResults.npz", results=allResults, allow_pickle=True)

np.savez("src/experimentation/CIFAR/CIFARResults.npz", results=allResults, allow_pickle=True)