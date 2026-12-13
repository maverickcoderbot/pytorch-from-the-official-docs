import torch

torch.manual_seed(1729)
flats = torch.tensor([[1.0, 2.], [1.5, 3.], [2.0, 3.]])
real_prices = torch.tensor([[200.], [300.], [350.]])
weights = torch.rand(2, 1, requires_grad=True)   # same knobs as Parts 3-4

learning_rate = 0.05
for step in range(2000):
    loss = ((flats @ weights - real_prices) ** 2).mean()
    if step % 400 == 0:
        print(step, round(loss.item(), 4))
    loss.backward()
    with torch.no_grad():
        weights -= learning_rate * weights.grad
        weights.grad = None          # start fresh next time

print("knobs:", weights.detach().flatten())
print("guess:", (flats @ weights).detach().flatten())
