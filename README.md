# Task 2 - Autograd using PyTorch

## 1. Project Overview

**Project Name:** Task 2 - Autograd

**Technology:** Python and PyTorch

**Objective:** Understand automatic differentiation, gradient calculation, gradient descent and gradient accumulation using PyTorch Autograd.

This project demonstrates how PyTorch automatically calculates gradients and how these gradients can be used to optimize model parameters using manual gradient descent.

## 2. Concepts Covered

- PyTorch tensors with `requires_grad=True`
- Automatic differentiation (Autograd)
- Gradient calculation using `backward()`
- Accessing gradients using `.grad`
- Manual gradient descent
- Gradient accumulation
- Clearing gradients using `grad.zero_()`
- Disabling gradient tracking using `torch.no_grad()`
- Disconnecting tensors using `detach()`
- CPU and GPU matrix multiplication
- CUDA availability checking
- Performance comparison between CPU and GPU

## 3. Project Structure

```text
Task_2_Autograd/
│
├── autograd.py
├── README.md
├── requirements.txt
├── .gitignore
└── Task_2_Autograd_GPU_Comparison.ipynb
```

## 4. Technologies and Libraries Used

- Python
- PyTorch
- NumPy
- Time
- Google Colab
- CUDA
- NVIDIA Tesla T4 GPU

## 5. Installation and Setup

### Step 1: Create a virtual environment

```powershell
python -m venv .venv
```

### Step 2: Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Run the Python program

```powershell
python autograd.py
```

## 6. Autograd - Gradient Calculation

Created weight and bias tensors using:

```python
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
```

Calculated the loss:

```python
loss = (w * 2 + b - 10) ** 2
```

Used `loss.backward()` to calculate gradients automatically.

### Expected and Actual Results

```text
Weight: 1.0
Bias: 0.0
Loss: 64.0

w.grad = -32.0
b.grad = -16.0
```

Both gradients match the expected hand calculations.

## 7. Manual Gradient Descent

Implemented manual gradient descent using PyTorch Autograd for 30 steps.

Learning rate:

```python
learning_rate = 0.05
```

Used the following operations during training:

- `backward()` to calculate gradients.
- `torch.no_grad()` to update parameters without tracking the update operations.
- `grad.zero_()` to clear gradients before the next iteration.

### Training Results

| Step | Loss | Weight |
|---|---:|---:|
| 5 | 0.250000 | 4.1000 |
| 10 | 0.000244 | 4.1969 |
| 15 | Approximately 0 | 4.1999 |
| 20 | Approximately 0 | 4.2000 |
| 25 | Approximately 0 | 4.2000 |
| 30 | Approximately 0 | 4.2000 |

### Final Results

```text
Final Weight: 4.199999809265137
Final Bias: 1.5999999046325684
Final Prediction: 10.0
```

The loss decreased during training, and the final prediction reached the target value of 10.0.

## 8. Gradient Accumulation Demonstration

Demonstrated what happens when gradients are not cleared between backward passes.

### After First backward()

```text
w.grad = -32.0
b.grad = -16.0
```

### After Second backward() Without Zeroing

```text
w.grad = -64.0
b.grad = -32.0
```

### After Clearing Gradients

```text
w.grad = 0.0
b.grad = 0.0
```

**Observation:** PyTorch accumulates gradients by default. Therefore, gradients should be cleared before the next training iteration when required.

## 9. Important Concepts Explained

1. **requires_grad=True:** Tells PyTorch to track tensor operations so that gradients can be calculated automatically.

2. **backward():** Computes gradients using automatic differentiation and stores them in the tensor's `.grad` attribute.

3. **detach():** Creates a tensor disconnected from the current computation graph, so subsequent operations on it are not tracked by Autograd.

## 10. Bonus Challenge - CPU vs GPU Matrix Multiplication

### Objective

Measure and compare the execution time of large matrix multiplication on CPU and GPU using PyTorch.

### GPU Environment

- Platform: Google Colab
- PyTorch Version: 2.14.1+cu130
- CUDA Available: True
- GPU: NVIDIA Tesla T4
- Matrix Size: 2048 × 2048
- Data Type: float32
- Number of Iterations: 10

### Benchmark Results

| Metric | CPU | GPU |
|---|---:|---:|
| Device | CPU | NVIDIA Tesla T4 |
| Matrix Size | 2048 × 2048 | 2048 × 2048 |
| Average Execution Time | 0.160993 seconds | 0.006037 seconds |

### Performance Comparison

```text
CPU Average Time: 0.160993 seconds
GPU Average Time: 0.006037 seconds

GPU Speedup: 26.67x

Maximum Result Difference: 0.000261

CPU and GPU results are matching.
```

### Performance Analysis

The NVIDIA Tesla T4 GPU completed the matrix multiplication significantly faster than the CPU in this experiment.

The GPU achieved approximately **26.67x speedup** compared to the CPU.

The small numerical difference of 0.000261 is due to floating-point computation differences between CPU and GPU.

The benchmark uses CPU and GPU computation timings with matrices prepared before the timed operations.

### Bonus Challenge Conclusion

Successfully completed the CPU and GPU matrix multiplication benchmark using PyTorch in Google Colab.

The experiment demonstrated the benefits of GPU acceleration for large matrix operations and provided practical experience with CUDA, tensor device management and execution-time measurement.

**Note:** The local Windows VS Code environment uses CPU-only PyTorch, so the GPU comparison was performed separately using Google Colab with NVIDIA Tesla T4.

## 11. Overall Learning Outcomes

After completing this task, I learned:

- How PyTorch Autograd works.
- How to calculate gradients automatically.
- How to implement manual gradient descent.
- Why gradient accumulation happens.
- Why `torch.no_grad()` and `grad.zero_()` are important.
- How `requires_grad` and `detach()` work.
- How to perform matrix multiplication using CPU and GPU.
- How to check CUDA availability.
- How to compare CPU and GPU performance using execution time.

## 12. Conclusion

Successfully completed Task 2 - Autograd using PyTorch.

Implemented automatic gradient calculation, manual gradient descent for 30 steps, gradient accumulation demonstration and CPU matrix multiplication.

Also completed the bonus challenge using Google Colab and NVIDIA Tesla T4 GPU, achieving a measured GPU speedup of approximately 26.67x compared to CPU execution.

The project demonstrates practical understanding of PyTorch Autograd, gradient optimization and GPU acceleration.
