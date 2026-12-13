import torch

torch.manual_seed(1729)
flats = torch.tensor([[1.0, 2.], [1.5, 3.], [2.0, 3.]])
real_prices = torch.tensor([[200.], [300.], [350.]])
weights = torch.rand(2, 1, requires_grad=True)

loss = ((flats @ weights - real_prices) ** 2).mean()
loss.backward()

# Turn the knobs against the gradient, in place (Part 3's warning)
try:
    weights -= 0.01 * weights.grad
except RuntimeError as e:
    print("error 1:", e)

# In-place on a value autograd saved for later
a = torch.tensor([1., 2.], requires_grad=True)
b = a * 2
c = b ** 2            # autograd keeps b to work out c's slope
b.add_(1)             # ...and we overwrite b
try:
    c.sum().backward()
except RuntimeError as e:
    print("error 2:", e)
