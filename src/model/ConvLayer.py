import numpy as np

class ConvLayer:
    def __init__(self, numKernals, kernalSize, kernalDepth, stride, transformationType, sinFrequency, linearPositioningScale, sinusoidalBase=10000, numSinusoidFrequencies=4):
        self.numKernals = numKernals
        self.kernalSize = kernalSize
        self.stride = stride
        self.kernalDepth = kernalDepth
        self.transformationType = transformationType.lower()
        if(transformationType.lower() == "normal"):
            self.transformation = self.normalTransformation
        elif(transformationType.lower() == "sin"):
            self.transformation = self.sinTransformation
            self.sinFrequency = sinFrequency
        elif(transformationType.lower() == "linear position" or transformationType.lower() == "linear"):
            self.transformation = self.linearPositionTransformation
            self.linearPositioningMatrix = self.createLinearScale(kernalSize, linearPositioningScale)
        elif(transformationType.lower() == "sqrt"):
            self.transformation = self.sqrtTransformation
        elif(transformationType.lower() == "sinusoidal"):
            self.transformation = self.sinusoidTransformation
            self.sinusoidalMatrix = self.createSinusoidMatrix(kernalSize, sinusoidalBase, numSinusoidFrequencies)

    def normalTransformation(self, region, kernalWeights, kernalBiases):
        return np.sum(region * kernalWeights) + kernalBiases
    
    def sinTransformation(self, region, kernalWeights, kernalBiases):
        transformedWeight = kernalWeights + np.sin(self.sinFrequency * kernalWeights)
        return np.sum(region * transformedWeight) + kernalBiases
    
    def createLinearScale(self, kernalSize, linearPositioningScale):
        scale = np.arange(1, kernalSize*kernalSize + 1).reshape(kernalSize, kernalSize)
        scale = 1 + linearPositioningScale * (scale - np.mean(scale)) / np.mean(scale)
        return scale

    def linearPositionTransformation(self, region, kernalWeights, kernalBiases):
        transformedWeight = kernalWeights * self.linearPositioningMatrix[np.newaxis, np.newaxis, :, :]
        return np.sum(region * transformedWeight) + kernalBiases
    
    def sqrtTransformation(self, region, kernalWeights, kernalBiases):
        # in the sqrt it uses the absolute value of kernal weights to prevent sqrt of a negative value and a small contanst is added to prevent division by zero
        # np.sign(kernalWeights) is done to keep the original sign (as np.sqrt will always return a positive number)
        transformedWeight = np.sign(kernalWeights) * np.sqrt(np.abs(kernalWeights) + 1e-8)
        return np.sum(region * transformedWeight) + kernalBiases

    def createSinusoidMatrix(self, kernalSize, base, numSinusoidFrequencies):
        y, x = np.meshgrid(np.arange(kernalSize), np.arange(kernalSize), indexing='ij')
        pos = y * kernalSize + x
        channels = []
        for i in range(numSinusoidFrequencies):
            denominator = np.power(base, 2 * i / numSinusoidFrequencies)
            channels.append(np.sin(pos / denominator))
            channels.append(np.cos(pos / denominator))
        sinusoid = np.stack(channels, axis=-1) # (kernalSize, kernalSize, 2*numSinusoidFrequencies)
        return np.mean(sinusoid, axis=-1)

    def sinusoidTransformation(self, region, kernalWeights, kernalBiases):
        transformedWeight = kernalWeights * self.sinusoidalMatrix[np.newaxis, np.newaxis, :, :]
        return np.sum(region * transformedWeight) + kernalBiases

    def forward(self, imageTensor):
        self.inputTensor = imageTensor
        batchSize, inputDepth, inputHeight, inputWidth = imageTensor.shape
        
        outputHeight = (inputHeight - self.kernalSize) // self.stride + 1
        outputWidth = (inputWidth - self.kernalSize) // self.stride + 1
        output = np.zeros((batchSize, self.numKernals, outputHeight, outputWidth))

        for b in range(batchSize):
            for k in range(self.numKernals):
                for i in range(outputHeight):
                    for j in range(outputWidth):
                        startI = i * self.stride
                        startJ = j * self.stride
                        region = imageTensor[b, :, startI: startI + self.kernalSize, startJ:startJ + self.kernalSize]
                        output[b, k, i, j] = self.transformation(region, self.kernalWeights[k], self.kernalBiases[k])
        return output 
    
    def backPropagation(self, errorPatch):
        batchSize, inputDepth, inputHeight, inputWidth = self.inputTensor.shape
        _, numKernals, outputHeight, outputWidth = errorPatch.shape

        weightGradients = np.zeros((self.numKernals, self.kernalDepth, self.kernalSize, self.kernalSize))
        biasGradients = np.zeros((self.numKernals,))
        inputErrorTerms = np.zeros_like(self.inputTensor)

        flippedKernals = self.kernalWeights[:, :, ::-1, ::-1]

        for b in range(batchSize):
            for k in range(self.numKernals):
                for i in range(outputHeight):
                    for j in range(outputWidth):
                        start_i = i * self.stride
                        start_j = j * self.stride
                        region = self.inputTensor[b, :, start_i:start_i + self.kernalSize, start_j:start_j + self.kernalSize]
                        weightGradients[k] += errorPatch[b, k, i, j] * region
                        inputErrorTerms[b, :, start_i:start_i + self.kernalSize, start_j:start_j + self.kernalSize] += errorPatch[b, k, i, j] * flippedKernals[k]

        biasGradients = np.sum(errorPatch, axis=(0, 2, 3))
        
        # chain rule for the sin transformation: dL/dW = dl/dK * (1 + alpha * cos(alpha * W))
        # alpha is sinFrequency, W is kernal weights
        if(self.transformationType == "sin"):
            weightGradients = weightGradients * (1 + self.sinFrequency * np.cos(self.sinFrequency * self.kernalWeights))
        elif(self.transformationType == "linear position" or self.transformationType == "linear"):
            weightGradients = weightGradients * self.linearPositioningMatrix[np.newaxis, np.newaxis, :, :]
        elif(self.transformationType == "sqrt"):
            weightGradients = weightGradients * 1 / (2 * np.sqrt(np.abs(self.kernalWeights) + 1e-8))
        elif(self.transformationType == "sinusoidal"):
            weightGradients = weightGradients * self.sinusoidalMatrix[np.newaxis, np.newaxis, :, :]

        return weightGradients, biasGradients, inputErrorTerms