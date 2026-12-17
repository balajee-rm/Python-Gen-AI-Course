import torch

probabilities = torch.tensor([0.40, 0.30, 0.15, 0.10, 0.05])
names = ["A", "B", "C", "D", "E"]

# ---------- Top-k sampling with k = 3 ----------
top_k_values, top_k_indices = torch.topk(probabilities, k=3)

# ---------- Top-p sampling with p = 0.70 ----------
sorted_probs, sorted_indices = torch.sort(probabilities, descending=True)
cumulative_probs = torch.cumsum(sorted_probs, dim=0)

# first position where the cumulative probability reaches 0.70
# (1e-6 guards against float rounding such as 0.6999999)
cutoff = (cumulative_probs >= 0.70 - 1e-6).nonzero()[0].item()
selected_tokens = sorted_indices[:cutoff + 1]

print("Top-k values:", top_k_values)
print("Top-k tokens:", top_k_indices)
print("Top-k names :", [names[i] for i in top_k_indices])
print()
print("Sorted probs     :", sorted_probs)
print("Cumulative probs :", cumulative_probs)
print("Top-p tokens:", selected_tokens)
print("Top-p names :", [names[i] for i in selected_tokens])