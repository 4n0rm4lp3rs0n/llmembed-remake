"""Patched DownstreamModel.py fixing bugs in ChunLiu-cs/LLMEmbed-ACL2024 (commit 996c2c9).

Bugs fixed vs author repo:
1. Removed `nn.Softmax(dim=1)` before `nn.CrossEntropyLoss()` (Double Softmax bug that
   caused severe gradient vanishing on 52-class imbalanced R52: 46/52 classes F1 = 0).
   Pass `return_probs=True` only if you explicitly need probabilities at inference.
2. Fixed `__main__` smoke test missing `SIGMA` argument (`DownstreamModel(2, 0.2)`).
"""
import torch
import torch.nn as nn


class DownstreamModel(nn.Module):
    def __init__(self, class_num, SIGMA):
        super(DownstreamModel, self).__init__()
        self.SIGMA = SIGMA
        self.compress_layers = nn.ModuleList()
        for _ in range(5):
            layers = [
                nn.Linear(4096, 1024),
                nn.ReLU(),
                nn.Dropout(0.5),
            ]
            self.compress_layers.append(nn.Sequential(*layers))

        self.fc1 = nn.Linear(4145, 1024)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(1024, 256)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(256, class_num)

    def forward(self, input_l, input_b, input_r, return_probs: bool = False):
        batch_size = input_l.shape[0]
        split_tensors = torch.split(input_l, 1, dim=1)
        aligned = []
        for i, split_tensor in enumerate(split_tensors):
            split_tensor = split_tensor.reshape(batch_size, -1)
            aligned.append(self.compress_layers[i](split_tensor))
        aligned.append(input_b)
        aligned.append(input_r)
        stacked = torch.stack(aligned, dim=1)
        # X * X^T -> (batch, 7, 7) -> (batch, 49)
        gram = torch.matmul(stacked, stacked.transpose(1, 2)).reshape(batch_size, -1)
        # Power Normalization: (1 - exp(-sigma*x)) / (1 + exp(-sigma*x)) = 2*sigmoid(sigma*x) - 1 = tanh(sigma*x / 2)
        # Note: Paper Eq. 3 has a typo writing "= tanh(2*sigma*x)".
        co = 2 * torch.sigmoid(self.SIGMA * gram) - 1

        avg_llama = torch.mean(input_l, dim=1)
        fused = torch.cat([co, avg_llama], dim=1)

        output = self.dropout1(self.relu1(self.fc1(fused)))
        output = self.dropout2(self.relu2(self.fc2(output)))
        logits = self.fc3(output)
        return torch.softmax(logits, dim=1) if return_probs else logits


if __name__ == "__main__":
    model = DownstreamModel(class_num=2, SIGMA=0.2)
    print(model)
