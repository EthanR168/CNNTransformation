import numpy as np

class NeuralNetwork:
    def __init__(self, layerSizes):
        self.layerSizes = layerSizes
    
    def ReLU(self, inputs):
        return np.maximum(inputs, 0)
    
    def ReLUDerivative(self, inputs):
        return np.where(inputs > 0, 1, 0)
    
    def softMax(self, values): 
        values = np.array(values, dtype=np.float64)
        maxVal = np.max(values, axis=1, keepdims=True)
        values = values - maxVal
        summ = np.sum(np.exp(values), axis=1, keepdims=True)
        out = np.exp(values) / summ
        return out

    def forward(self, inputs):
        inputs = self.flatternTensor(inputs)
        self.preActivations = []
        self.activations = [inputs]
        
        for i in range(len(self.weights)):
            preActivation = np.dot(inputs, self.weights[i]) + self.biases[i]
            self.preActivations.append(preActivation)
            if(i == len(self.layerSizes) - 1):
                inputs = self.softMax(preActivation)
            else:
                inputs = self.ReLU(preActivation)
            self.activations.append(inputs)
        return inputs

    def backPropagation(self, outputs, labels):
        errorTerms = outputs - labels # this simplification is due to cross entropy and softmax being used (for output layer)
        allWeightGradients = []
        allBiasGradients = []

        for i in reversed(range(len(self.weights))):
            previousActivation = self.activations[i]
            weightGrad = previousActivation.T @ errorTerms
            biasGrad = np.sum(errorTerms, axis=0)
            allWeightGradients.insert(0, weightGrad)
            allBiasGradients.insert(0, biasGrad)

            if(i != 0):
                errorTerms = (errorTerms @ self.weights[i].T) * self.ReLUDerivative(self.preActivations[i-1])

        inputError = errorTerms @ self.weights[0].T
        inputError = inputError.reshape(self.originalShape)
        return allWeightGradients, allBiasGradients, inputError
    
    def flatternTensor(self, inputs):
        batchSize = inputs.shape[0]
        self.originalShape = inputs.shape
        return inputs.reshape(batchSize, -1)