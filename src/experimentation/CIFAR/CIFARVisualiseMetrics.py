import numpy as np
import matplotlib.pyplot as plt

# Load results
results_file = "src/experimentation/CIFAR/CIFARResults.npz"
data = np.load(results_file, allow_pickle=True)
allResults = data['results'].item()

transformations = ["normal", "sin", "linear", "sqrt", "sinusoidal"]
numRuns = 5
epochs = 50

# --- Plot average accuracy and loss per transformation ---
plt.figure(figsize=(14, 6))

# Accuracy plot
plt.subplot(1, 2, 1)
for transform in transformations:
    avg_accuracy = np.zeros(epochs)
    for run in range(1, numRuns + 1):
        for epoch in range(1, epochs + 1):
            avg_accuracy[epoch-1] += allResults[transform][run][epoch]["accuracy"]
    avg_accuracy /= numRuns
    plt.plot(range(1, epochs + 1), avg_accuracy, label=transform)
plt.title("Average Accuracy per Transformation")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

# Loss plot
plt.subplot(1, 2, 2)
for transform in transformations:
    avg_loss = np.zeros(epochs)
    for run in range(1, numRuns + 1):
        for epoch in range(1, epochs + 1):
            avg_loss[epoch-1] += allResults[transform][run][epoch]["loss"]
    avg_loss /= numRuns
    plt.plot(range(1, epochs + 1), avg_loss, label=transform)
plt.title("Average Loss per Transformation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(f"src/experimentation/CIFAR/graphs/metrics.png", dpi=300)
plt.show()