
# Task 2 - Autograd using PyTorch

## Objective
Understand automatic differentiation and gradient
calculation using PyTorch Autograd.

## Concepts Covered
- requires_grad=True
- Automatic gradient calculation
- loss.backward()
- w.grad and b.grad
- Manual gradient descent (30 steps)
- Gradient accumulation
- grad.zero_()
- torch.no_grad()
- detach()
- CPU and GPU matrix multiplication

## Libraries Used
- Python
- PyTorch
- NumPy
- Time

## How to Run

1. Activate the virtual environment.

2. Install dependencies:

   pip install -r requirements.txt

3. Execute:

   python autograd.py

## Expected Gradient Output

w.grad = -32.0
b.grad = -16.0

## Gradient Descent Results

Training completed for 30 steps.

Final Weight: approximately 4.2
Final Bias: approximately 1.6
Final Prediction: 10.0

## Gradient Accumulation

First backward():
w.grad = -32.0
b.grad = -16.0

Second backward() without zeroing:
w.grad = -64.0
b.grad = -32.0

After zeroing:
w.grad = 0.0
b.grad = 0.0

## Important Concepts

1. requires_grad=True: Tells PyTorch to track tensor operations for automatic gradient calculation.
2. backward(): Calculates gradients and stores them in the .grad attribute.
3. detach(): Creates a tensor disconnected from the current computation graph.

## Bonus Challenge

Performed CPU matrix multiplication using 1024 x 1024 matrices.

CPU benchmark completed successfully.

GPU comparison can be performed using Google Colab
with an available GPU runtime.

## Learning Outcome

Learned automatic differentiation, gradient calculation,
manual gradient descent, gradient accumulation and
PyTorch computation graph management.
