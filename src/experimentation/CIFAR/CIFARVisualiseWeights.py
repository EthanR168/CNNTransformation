import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import norm

results_file = "src/experimentation/CIFAR/CIFARResults.npz"
data = np.load(results_file, allow_pickle=True)
allResults = data['results'].item()

transformations = ["sin", "linear", "sqrt", "sinusoidal"]  # normal is reference
num_runs = 5
kernel_index = 0
final_epoch = 50

kernelShape = allResults["normal"][1][final_epoch]["kernalWeights"][kernel_index].shape
num_channels = kernelShape[0]
kernalSize = kernelShape[1]

linearPositioningScale = 0.2
sinusoidalBase = 10000
numSinusoidFrequencies = 4

# Linear matrix
scale = np.arange(1, kernalSize*kernalSize + 1).reshape(kernalSize, kernalSize)
linearMatrix = 1 + linearPositioningScale * (scale - np.mean(scale)) / np.mean(scale)

# Sinusoidal matrix
y, x = np.meshgrid(np.arange(kernalSize), np.arange(kernalSize), indexing='ij')
pos = y * kernalSize + x
channels_list = []
for i in range(numSinusoidFrequencies):
    denominator = np.power(sinusoidalBase, 2 * i / numSinusoidFrequencies)
    channels_list.append(np.sin(pos / denominator))
    channels_list.append(np.cos(pos / denominator))
sinusoidalMatrix = np.mean(np.stack(channels_list, axis=-1), axis=-1)

def undoSin(W):
    #Invert the transformation: W_transformed = W_original + Sin(0.5 * W_original)
    #To invert, you need to use recursion:
    #W_original = W_transformerd - Sin(0.5 * W_original)

    W_original = np.copy(W)
    for _ in range(10):
        W_original = W - np.sin(0.5 * W_original)
    return W_original

def undo_transformation(trans_type, W, linearMatrix=None, sinusoidalMatrix=None):
    if trans_type == "normal":
        return W
    elif trans_type in ["linear", "linear position"]:
        return W / linearMatrix[np.newaxis, :, :]
    elif trans_type == "sqrt":
        epsilon = 1e-8
        return np.sign(W) * (W**2 - epsilon)
    elif trans_type == "sinusoidal":
        return W / sinusoidalMatrix[np.newaxis, :, :]
    elif trans_type == "sin":
        return undoSin(W)
    return W

def cosine_similarity(a, b):
    return np.dot(a.flatten(), b.flatten()) / (norm(a.flatten()) * norm(b.flatten()))

for transform in transformations:
    avgSimilarity = []
    fig, axes = plt.subplots(num_channels, num_runs, figsize=(4*num_runs, 4*num_channels))
    for run in range(1, num_runs + 1):
        transformed_W = allResults[transform][run][final_epoch]["kernalWeights"][kernel_index]
        untransformed_W = undo_transformation(transform, transformed_W, linearMatrix, sinusoidalMatrix)
        normal_W = allResults["normal"][run][final_epoch]["kernalWeights"][kernel_index]      
        for c in range(num_channels):
            ax = axes[c, run-1] if num_channels > 1 else axes[run-1]            
            combined = np.hstack([transformed_W[c], untransformed_W[c], normal_W[c]])
            im = ax.imshow(combined, cmap='viridis')
            sim = cosine_similarity(untransformed_W[c], normal_W[c])
            avgSimilarity.append(sim)
            ax.set_title(f"Run {run} - Ch {c}\nCosSim: {sim:.3f}", fontsize=8)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.suptitle(f"{transform.capitalize()} Transformation: Transformed → Untransformed → Normal", fontsize=16)
    plt.tight_layout(rect=[0, 0.1, 1, 0.96])
    
    plt.savefig(f"src/experimentation/CIFAR/graphs/{transform}_kernalComparison.png", dpi=300)
    plt.close(fig)

    # --- Bar chart for average similarity ---
    fig2, ax2 = plt.subplots(figsize=(6,4))
    ax2.bar([transform], [np.mean(avgSimilarity)], color='skyblue')
    ax2.set_ylabel("Average Cosine Similarity")
    ax2.set_title(f"Average Similarity for {transform.capitalize()} Transformation")
    ax2.text(0, np.mean(avgSimilarity) + 0.01, f"{np.mean(avgSimilarity):.3f}", ha='center', fontsize=10)

    plt.savefig(f"src/experimentation/CIFAR/graphs/{transform}_barChart.png", dpi=300)
    plt.close(fig)
