# Kernel Weight Transformations in Convolutional Neural Networks

Convolutional neural networks rely heavily on good weight initialisation and normalisation strategies, rather than looking at the kernels themselves for improving performance. 

---

## Project Overview

I started this project wondering: **What happens if we transform CNN kernel weights before applying them to input data?**

Most CNNs apply weights directly to inputs. This project investigates whether transformations (such as square root, sin, linear mapping, sinusoidal encoding) can improve learning by modifying how kernels process information. We are also testing how close trained weights are to normal weights if you were to undo the transformation, to see if the CNN adapts to the transformation to reach a minimum.

### Key Finding

**Square root transformations improve accuracy by 2% (28.5% to 30.3%)** on CIFAR-10, showing that kernel transformations can enhance CNN performance by modifying how kernels process information.

---

## Results Summary

| Transformation    | Final Accuracy | Improvement vs Baseline | Cosine Similarity |
|-------------------|----------------|-------------------------|-------------------|
| Sqrt              | 30.3%          | 1.8%                    | 0.827             |
| Sin               | 29.6%          | 1.1%                    | 0.993             |
| Linear            | 28.5%          | 0.0%                    | 0.986             |
| Normal (baseline) | 28.5%          | ----                    | 1.000             |
| Sinusoidal        | 26.8%          | -1.7%                   | 0.841             |

Results averaged over 5 runs for 50 epochs on CIFAR-10.

![Transformation Metrics Plot](src/experimentation/CIFAR/graphs/metrics.png)

---

## Methodology

### Experiment Design
-   **Dataset:** CIFAR-10 (50,000 training images, 32x32 RGB)
-   **Architecture:** Minimal CNN (1 conv kernel 3x4x4, stride 4) -> Flatten -> [64, 10] FFN 
-   **Training:** 50 epochs, batch size 32, learning rate 0.002
-   **Runs:** 5 independent runs with identical weights initialisation
-   **Metric:** Accuracy and cross entropy loss

### Transformations Tested

**1. Normal (Baseline)**
```python
W = W
```
Standard CNN, no transformation applied.


**2. Square Root (Best Performer)**
```python
W = sign(W) * sqrt(|W| + eps)
```
Compresses large weights more than small weights, creating balanced feature maps,

**Why it works:**
-   Prevents weights from exploding
-   Acts as a hidden regularisation

**3. Sin**
```python
W = W + sin(0.5 * W)
```
Adds periodic oscillations to weights,

**Why it works:**
-   Minimal disruption (0.993 similarity)

**4. Linear Position**
```python
scale = positionDependantMatrix
W = W * scale
```
Scales weights based on position in kernel.

**Why it works:**
-   Creates positional bias
-   Smooth gradient across kernel

**5. Sinusoidal (Transformer style):**
```python
W = W * positionalEncoding(position)
```
Applies transformer style positional encoding to kernel weights.

**Why it fails:**
-   Creates position dependant features (bad for CNNs)

---

## Key Insights

**1. Similarity Performance Paradox**
**Counterintuitive findings:** Lower similarity to normal kernels correlates with better performance (for some transformations).
-   Sqrt (0.827 similarity) performs best
-   Sin (0.993 similarity) performs well, but not as well
-   Sinusoidal (0.841 similarity) performs the worst

**Implication:** Deviation from the standard kernel can improve learning.

**2. Architecture Matters**
The minimal architecture (1 kernel) amplifies transformation effects:
-   Limited capacity means quality matters over quantity
-   No redundancy, as every weight must contribute

**Prediction:** Effects would be smaller but still present in larger CNNs (32-64 kernels).

**3. Gradient Effects Are Critical**
Transformations affect both forward and backward passes:

|Transformation | Forward Effect           | Gradient Effect                   |
|---------------|--------------------------|-----------------------------------|
| Sqrt          | Compresses large Weights | Amplify small weight gradients    |
| Sin           | Adds oscillation         | Weight dependent learning rate    |
| Linear        | Positional scaling       | Position dependent learning rates |
| Sinusoidal    | Positional encoding      | Unstable spatial learning         |

**4. Loss vs Accuracy**
All methods converge to a similar loss (0.09) but different accuracies, indicating:
-   Transformations affect feature quality
-   Similar confidence does not equal similar correctness

**5. The Effect of Linearity**
Both Linear and normal have the same accuracy throughout training, 
indicating:
-   Linear transformations do not affect the quality of the feature maps

---

## Detailed Results

### Training Metrics

![Transformation Metrics Plot](src/experimentation/CIFAR/graphs/metrics.png)

**Observations:**
-   Loss curves converge similarly despite accuracy differences
-   All methods show rapid improvement in the first 10 epochs
-   Sinusoidal lags throughout training (in accuracy)
-   Normal and Linear have overlapping accuracies

### Kernel Visualisation


![Sin heatmap](src/experimentation/CIFAR/graphs/sin_kernalComparison.png)
![Sqrt heatmap](src/experimentation/CIFAR/graphs/sqrt_kernalComparison.png)
![Linear heatmap](src/experimentation/CIFAR/graphs/linear_kernalComparison.png)
![Sinusoidal heatmap](src/experimentation/CIFAR/graphs/sinusoidal_kernalComparison.png)

The heatmaps show transformed to untransformed to normal weights across 5 runs and 3 RGB channels.

**Key observations:**
-   **Linear & Sin:** Similar patterns with high cosine similarity (0.986 and 0.993)
-   **Sinusoidal:** The transformed and normal weight are similar but the untransformed is quite different.
-   **Sqrt:** Pattern is similar to the normal weight with some areas of higher differences.

---

## Technical Explanation

### Why Square Root works

The sqrt transformations create three beneficial effects:
1. **Different Levels of Compression**
-   Small weights (0.01) become 0.1 (10x increase)
-   Large weights (0.25) become 0.5 (2x increase)
-   Balances weight contributions

2. **Adaptive Learning Rates**
-   Small weights learn faster, so they prevent "dying weights"
-   Small weights (0.01), gradient is multiplied by 5x
-   Small weights (0.25), gradient is multiplied by 1x

3. **Regularisation**
-   Compresses large values, so it prevents overfitting
-   No penalty term needed

---

## Conclusion

Non linear transformations of CNN kernel weights can influence learning dynamics and feature quality without altering architecture. The square root transformation acts as an implicit regularisation technique that improves performance on CIFAR-10.

### What Surprised Me

The similarity performance paradox was unexpected, because I originally thought higher similarity would mean better performance, but the data showed the opposite for some transformations. This could be explored further to find if how kernels work is the most optimal way to extract features.