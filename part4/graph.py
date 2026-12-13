import torch

torch.manual_seed(1729)

# Part 3's flats: size (in 100 m^2) and rooms -> real price (thousands)
flats = torch.tensor([[1.0, 2.],
                      [1.5, 3.],
                      [2.0, 3.]])
real_prices = torch.tensor([[200.], [300.], [350.]])

weights = torch.rand(2, 1, requires_grad=True)   # same knobs as Part 3
print(weights)

guess = flats @ weights
loss = ((guess - real_prices) ** 2).mean()   # one number: how wrong
print("loss:", loss)

print("leaf?", weights.is_leaf, guess.is_leaf, loss.is_leaf)
print("made by:", guess.grad_fn.name(), "->", loss.grad_fn.name())

print("grad before:", weights.grad)
loss.backward()
print("grad after: ", weights.grad.flatten())
