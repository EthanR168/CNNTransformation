import numpy as np

class CNN:
    def __init__(self, batchSize):
        self.batchSize = batchSize
        self.layers = []

    def addLayers(self, layerClass):
        self.layers.append(layerClass)
    
    def CrossEntropyLossFunction(self, outputs, labels):
        outputs = np.clip(outputs, 1e-10, 1-1e-10)
        return -np.sum(np.array(labels) * np.log(outputs)) / outputs.shape[0]

    def forwardPropagation(self, input):
        for layer in self.layers:
            input = layer.forward(input)
        return input
    
    def backPropagation(self, outputs, labels):
        NNWeightGradients, NNBiasGradients, errorTerms = self.layers[-1].backPropagation(outputs, labels) # Neural network
        Gradients = {
            "NN_W": NNWeightGradients,
            "NN_b": NNBiasGradients,
        }
        Parameters = {
            "NN_W": self.layers[-1].weights,
            "NN_b": self.layers[-1].biases,
        }

        for layer in reversed(range(len(self.layers) - 1)):
            convWeightGradients, convBiasGradients, errorTerms = self.layers[layer].backPropagation(errorTerms)
            Gradients.update({f"Conv.{layer}.W": convWeightGradients})
            Parameters.update({f"Conv.{layer}.W": self.layers[layer].kernalWeights})
            
            Gradients.update({f"Conv.{layer}.b": convBiasGradients})
            Parameters.update({f"Conv.{layer}.b": self.layers[layer].kernalBiases})
        return Gradients, Parameters
    
    def optimise(self, inputs, labels, learningRate):
        allOutputs = []
        allLabels = []
        for i in range(0, len(inputs), self.batchSize):
            batchData = inputs[i: i + self.batchSize]
            batchLabels = labels[i: i + self.batchSize]
            allLabels.append(batchLabels)

            outputs = self.forwardPropagation(batchData)
            allOutputs.append(outputs)

            Gradients, Parameters = self.backPropagation(outputs, batchLabels)

            Gradients, Parameters = self.updateParameters(Gradients, Parameters, learningRate)
        return allOutputs, allLabels

    def updateParameters(self, Gradients, Parameters, learningRate):
        for key in Parameters:
            if(key == "NN_W" or key == "NN_b"): # Neural network paramets are inhomegous and so need to be handled differantly
                for param in range(len(Parameters[key])):
                    Parameters[key][param] -= learningRate * (Gradients[key][param] / self.batchSize)
            else: # every other parameters are Kernal weights (Matrix) or Kernal bias
                Parameters[key] -= learningRate * (Gradients[key] / self.batchSize)
        return Gradients, Parameters
    
    def train(self, inputs, labels, learningRate):
        correct = 0
        loss = 0
        allOutputs, allLabels = self.optimise(inputs, labels, learningRate) # allOutputs shape: (numBatches, batchSize, outputSize)  <- outputSize is 10 for MNIST
        
        for b in range(len(allOutputs)):
            loss += self.CrossEntropyLossFunction(allOutputs[b], allLabels[b])
            predicted = np.argmax(allOutputs[b], axis=1)
            true = np.argmax(allLabels[b], axis=1)
            correct += np.sum(predicted == true)

        return float(correct / (len(allOutputs) * self.batchSize)) * 100, float(loss / (len(allOutputs) * self.batchSize))