
import torch
import time


print("TASK 2 - AUTOGRAD USING PYTORCH")
print("-" * 50)


# 1. Calculate gradients using Autograd

print("\n1. GRADIENT CALCULATION")

# Create weight and bias
weight = torch.tensor(1.0, requires_grad=True)
bias = torch.tensor(0.0, requires_grad=True)

# Calculate the loss
loss = (weight * 2 + bias - 10) ** 2

print("Weight:", weight.item())
print("Bias:", bias.item())
print("Loss:", loss.item())

# Let PyTorch calculate the gradients
loss.backward()

print("\nCalculated Gradients:")
print("Weight gradient:", weight.grad.item())
print("Bias gradient:", bias.grad.item())


# 2. Manual gradient descent for 30 steps

print("\n2. MANUAL GRADIENT DESCENT")

weight = torch.tensor(1.0, requires_grad=True)
bias = torch.tensor(0.0, requires_grad=True)

learning_rate = 0.05

for step in range(30):

    # Calculate the loss
    loss = (weight * 2 + bias - 10) ** 2

    # Calculate gradients
    loss.backward()

    # Update weight and bias
    with torch.no_grad():
        weight -= learning_rate * weight.grad
        bias -= learning_rate * bias.grad

    # Clear gradients before the next step
    weight.grad.zero_()
    bias.grad.zero_()

    # Display progress after every 5 steps
    if (step + 1) % 5 == 0:
        print(
            f"Step {step + 1}: "
            f"Loss = {loss.item():.6f}, "
            f"Weight = {weight.item():.4f}, "
            f"Bias = {bias.item():.4f}"
        )

print("\nFinal Weight:", weight.item())
print("Final Bias:", bias.item())
print("Final Prediction:", (weight * 2 + bias).item())


# 3. Demonstrate gradient accumulation

print("\n3. GRADIENT ACCUMULATION")

test_weight = torch.tensor(1.0, requires_grad=True)
test_bias = torch.tensor(0.0, requires_grad=True)

# First backward pass
loss = (test_weight * 2 + test_bias - 10) ** 2
loss.backward()

print("\nAfter first backward():")
print("Weight gradient:", test_weight.grad.item())
print("Bias gradient:", test_bias.grad.item())

# Run backward() again without clearing the gradients
loss = (test_weight * 2 + test_bias - 10) ** 2
loss.backward()

print("\nAfter second backward() without zeroing:")
print("Weight gradient:", test_weight.grad.item())
print("Bias gradient:", test_bias.grad.item())

# Clear the accumulated gradients
test_weight.grad.zero_()
test_bias.grad.zero_()

print("\nAfter clearing gradients:")
print("Weight gradient:", test_weight.grad.item())
print("Bias gradient:", test_bias.grad.item())


# 4. CPU and GPU matrix multiplication

print("\n4. CPU AND GPU MATRIX MULTIPLICATION")

size = 1024

# Create two random matrices
matrix_a = torch.randn(size, size)
matrix_b = torch.randn(size, size)

print(f"\nMatrix Size: {size} x {size}")

# Measure CPU execution time
start_time = time.perf_counter()

for _ in range(3):
    cpu_result = torch.matmul(matrix_a, matrix_b)

cpu_time = (time.perf_counter() - start_time) / 3

print(f"CPU Average Time: {cpu_time:.6f} seconds")

# Check whether a GPU is available
if torch.cuda.is_available():

    device = torch.device("cuda")

    # Move matrices to GPU
    gpu_a = matrix_a.to(device)
    gpu_b = matrix_b.to(device)

    # Warm up the GPU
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
        speedup = cpu_time / gpu_time
        print(f"GPU Speedup: {speedup:.2f}x")

else:
    print("\nGPU is not available.")
    print("CPU benchmark completed successfully.")
    print("Use Google Colab with GPU runtime for GPU comparison.")


# 5. Final summary

print("\n" + "-" * 50)
print("TASK 2 COMPLETED SUCCESSFULLY!")
print("-" * 50)

print("Expected weight gradient: -32.0")
print("Expected bias gradient: -16.0")

print("Autograd, gradient descent and gradient accumulation tested.")
