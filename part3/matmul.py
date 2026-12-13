import torch

# 3 shopping baskets: how many apples and bread loaves
baskets = torch.tensor([[2., 1.],
                        [0., 3.],
                        [5., 2.]])     # shape (3, 2)
# price of one apple, one loaf
prices = torch.tensor([[0.5],
                       [2.0]])        # shape (2, 1)

totals = baskets @ prices             # matrix multiplication
print(totals)
print(baskets.shape, "@", prices.shape, "->", totals.shape)

# The inner sizes must match: (3, 2) @ (3, 2) does not
try:
    baskets @ baskets
except RuntimeError as err:
    print("error:", err)

print((baskets @ baskets.T).shape)    # .T flips rows and columns
