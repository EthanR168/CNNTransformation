import numpy as np

numRuns = 5

numKernals = 1
kernalSize = 4
kernalDepth = 3
NNLayers = [64, 10]

allInitialWeights = {}

for run in range(1, numRuns + 1):
    # CNN weights / biases
    bounds =  np.sqrt(2 / kernalSize) # He initialisation
    kernalWeights = (np.random.normal(0, bounds, size=(numKernals, kernalDepth, kernalSize, kernalSize)))
    kernalBiases = np.zeros((numKernals))

    allInitialWeights[f"{run}.cnn.weights"] = kernalWeights
    allInitialWeights[f"{run}.cnn.biases"] = kernalBiases

    # NN weights / biases
    weights = []
    biases = []
    for i in range(1, len(NNLayers)):
        currSize = NNLayers[i]
        lastSize = NNLayers[i - 1]
        bounds = np.sqrt(2 / lastSize) # He initialisation 
        weights.append(np.random.normal(0, bounds, size=(lastSize, currSize)).astype(np.float32))
        biases.append(np.random.normal(0, bounds, size=(currSize)).astype(np.float32))

    allInitialWeights[f"{run}.nn.weights"] = weights
    allInitialWeights[f"{run}.nn.biases"] = biases

np.savez("src/experimentation/CIFAR/CIFARinitialWeights.npz", **allInitialWeights)