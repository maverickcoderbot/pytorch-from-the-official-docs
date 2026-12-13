import torch

torch.manual_seed(1729)

# 3 flats: size (in 100 m^2) and number of rooms
flats = torch.tensor([[1.0, 2.],
                      [1.5, 3.],
                      [2.0, 3.]])
real_prices = torch.tensor([[200.],
                            [300.],
                            [350.]])   # in thousands

weights = torch.rand(2, 1)   # 2 random "knobs"
guess = flats @ weights
print("weights:", weights.flatten())
print("guess:  ", guess.flatten())
print("real:   ", real_prices.flatten())
print("off by: ", (guess - real_prices).flatten())

# Knobs that DO work exist (we cheat: we made the data)
print("cheat:  ", (flats @ torch.tensor([[100.], [50.]])).flatten())
