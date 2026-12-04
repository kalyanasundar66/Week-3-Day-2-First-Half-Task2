
# Task 2: Autograd using PyTorch

import torch
import time

print("=" * 55)
print("TASK 2 - AUTOGRAD")
print("=" * 55)


# --------------------------------------------------
# 1. Calculate Gradients using Autograd
# --------------------------------------------------

print("\n1. CALCULATING GRADIENTS")

# Create weight and bias tensors
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

# Calculate loss
loss = (w * 2 + b - 10) ** 2

print("Weight:", w.item())
print("Bias:", b.item())
print("Loss:", loss.item())

# Calculate gradients automatically
loss.backward()

# Display gradients
print("\nGradients:")
print("w.grad =", w.grad.item())
print("b.grad =", b.grad.item())


# --------------------------------------------------
# 2. Manual Gradient Descent for 30 Steps
# --------------------------------------------------

print("\n2. MANUAL GRADIENT DESCENT")

# Initialize weight and bias
weight = torch.tensor(1.0, requires_grad=True)
bias = torch.tensor(0.0, requires_grad=True)

# Set learning rate
learning_rate = 0.05

# Train for 30 steps
for step in range(30):

    # Calculate loss
    current_loss = (weight * 2 + bias - 10) ** 2

    # Calculate gradients
    current_loss.backward()

    # Update parameters without tracking gradients
    with torch.no_grad():
        weight -= learning_rate * weight.grad
        bias -= learning_rate * bias.grad

    # Clear gradients before next iteration
    weight.grad.zero_()
    bias.grad.zero_()

    # Print progress every 5 steps
    if (step + 1) % 5 == 0:
        print(
            f"Step {step + 1}: "
            f"Loss = {current_loss.item():.6f}, "
            f"Weight = {weight.item():.4f}, "
            f"Bias = {bias.item():.4f}"
        )

print("\nFinal Weight:", weight.item())
print("Final Bias:", bias.item())

print("Final Prediction:", (weight * 2 + bias).item())


# --------------------------------------------------
# 3. Demonstrate Gradient Accumulation
# --------------------------------------------------

print("\n3. GRADIENT ACCUMULATION")

# Create separate tensors
w_test = torch.tensor(1.0, requires_grad=True)
b_test = torch.tensor(0.0, requires_grad=True)

# First backward pass
loss1 = (w_test * 2 + b_test - 10) ** 2
loss1.backward()

print("\nAfter first backward():")
print("w.grad =", w_test.grad.item())
print("b.grad =", b_test.grad.item())

# Second backward pass without clearing gradients
loss2 = (w_test * 2 + b_test - 10) ** 2
loss2.backward()

print("\nAfter second backward() without zeroing:")
print("w.grad =", w_test.grad.item())
print("b.grad =", b_test.grad.item())

# Clear accumulated gradients
w_test.grad.zero_()
b_test.grad.zero_()

print("\nAfter zeroing gradients:")
print("w.grad =", w_test.grad.item())
print("b.grad =", b_test.grad.item())


# --------------------------------------------------
# 4. Bonus: CPU and GPU Matrix Multiplication
# --------------------------------------------------

print("\n4. CPU AND GPU MATRIX MULTIPLICATION")

# Create two large random matrices
size = 1024

matrix_a = torch.randn(size, size)
matrix_b = torch.randn(size, size)

print(f"\nMatrix Size: {size} x {size}")

# Measure CPU execution time
start_time = time.perf_counter()

for _ in range(3):
    cpu_result = torch.matmul(matrix_a, matrix_b)

cpu_time = (time.perf_counter() - start_time) / 3

print(f"CPU Average Time: {cpu_time:.6f} seconds")

# Check GPU availability
if torch.cuda.is_available():

    device = torch.device("cuda")

    # Move matrices to GPU
    gpu_a = matrix_a.to(device)
    gpu_b = matrix_b.to(device)

    # Warm up GPU
    for _ in range(2):
        gpu_result = torch.matmul(gpu_a, gpu_b)

    torch.cuda.synchronize()

    # Measure GPU execution time
    start_time = time.perf_counter()

    for _ in range(3):
        gpu_result = torch.matmul(gpu_a, gpu_b)

    torch.cuda.synchronize()

    gpu_time = (time.perf_counter() - start_time) / 3

    print(f"GPU Average Time: {gpu_time:.6f} seconds")

    if gpu_time > 0:
        print(f"GPU Speedup: {cpu_time / gpu_time:.2f}x")

else:
    print("\nGPU is not available.")
    print("CPU benchmark completed successfully.")
    print("Use Google Colab GPU for GPU comparison.")


# --------------------------------------------------
# 5. Final Summary
# --------------------------------------------------

print("\n" + "=" * 55)
print("TASK 2 COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("Expected w.grad = -32.0")
print("Expected b.grad = -16.0")

print("Autograd, gradient descent and accumulation tested.")
