import torch

x = torch.tensor(3.0, requires_grad=True)   # "track me"
y = x ** 2
print("y:", y)

y.backward()          # work out the slope of y at this x
print("x.grad:", x.grad)

# Check by hand: nudge x a tiny bit to the right
print(f"y at 3.01: {3.01 ** 2:.4f}")   # 9 -> 9.0601: up about 6 x 0.01
