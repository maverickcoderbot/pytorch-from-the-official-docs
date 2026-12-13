import torch

torch.manual_seed(1729)
flats = torch.tensor([[1.0, 2.], [1.5, 3.], [2.0, 3.]])
real_prices = torch.tensor([[200.], [300.], [350.]])
weights = torch.rand(2, 1, requires_grad=True)

loss = ((flats @ weights - real_prices) ** 2).mean()
print("loss before:", loss.item())
loss.backward()

learning_rate = 0.01
with torch.no_grad():                 # don't record this step
    weights -= learning_rate * weights.grad
    print("tracked inside?", (flats @ weights).requires_grad)

guess = flats @ weights
# detach(): same numbers, without the history (cleaner printing)
print("weights:", weights.detach().flatten())
print("guess:  ", guess.detach().flatten())
loss = ((guess - real_prices) ** 2).mean()
print("loss after: ", loss.item())
