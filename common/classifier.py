"""
The fault classifier used to test generated signals as training data: WDCNN (Zhang, Peng, Li, Chen & Zhang
2017, Sensors 17(2):425, Table 2), trained from scratch on each training set.

    conv 64 x 1, stride 16, 16 filters; then conv 3 x 1 with 32, 64, 64, 64 filters; each followed by
    batch normalisation, ReLU and max-pooling by 2; a layer of 100; one output per class
The first filter spans 64 samples (5.3 ms), about one ring-down of a 3 kHz housing mode, so the first layer
sees whole impacts. The paper uses 2048-sample windows; here they are 1024, so the last feature map is shorter.

The paper gives the optimiser (Adam) but no step size, batch size or length. Here: step size 1e-3, batch 64 and
a fixed 1500 updates whatever the size of the training set. The final network is scored.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

UPDATES, BATCH, STEP_SIZE = 1500, 64, 1e-3


class WDCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()

        def block(c_in, c_out, kernel, stride, pad):
            return nn.Sequential(nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=pad),
                                 nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(2, 2))
        self.features = nn.Sequential(block(1, 16, 64, 16, 24), block(16, 32, 3, 1, 1), block(32, 64, 3, 1, 1),
                                      block(64, 64, 3, 1, 1), block(64, 64, 3, 1, 0))
        self.fc = nn.Sequential(nn.Linear(64, 100), nn.BatchNorm1d(100), nn.ReLU())
        self.out = nn.Linear(100, n_classes)

    def forward(self, x):                                # x: [batch, 1024]
        return self.out(self.fc(self.features(x[:, None, :]).flatten(1)))


def train_and_score(x_train, y_train, x_test, y_test, seed, n_classes=10):
    """Returns the mean per-class recall ("score"), the recall of each class and the confusion matrix.

    The start weights depend on the seed only, so all training sets of one seed start from the same network.
    """
    torch.manual_seed(int(np.random.default_rng([77, seed]).integers(2 ** 31)))
    net = WDCNN(n_classes)
    opt = torch.optim.Adam(net.parameters(), lr=STEP_SIZE)
    x = torch.as_tensor(np.asarray(x_train, dtype=np.float32))
    y = torch.as_tensor(np.asarray(y_train, dtype=np.int64))
    rng = np.random.default_rng([78, seed, len(x)])
    order, pos = rng.permutation(len(x)), 0
    net.train()
    for _ in range(UPDATES):
        if pos + BATCH > len(order):                     # new pass over the data; the last partial batch is dropped
            order, pos = rng.permutation(len(x)), 0
        idx = order[pos:pos + BATCH]
        pos += BATCH
        loss = F.cross_entropy(net(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(torch.as_tensor(np.asarray(x_test[i:i + 512], dtype=np.float32)))
                          for i in range(0, len(x_test), 512)]).argmax(1).numpy()
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_test, pred):
        confusion[int(t), int(p)] += 1
    recall = confusion.diagonal() / np.maximum(confusion.sum(axis=1), 1)
    return {"score": float(recall.mean()), "recall": recall.tolist(), "confusion": confusion.tolist()}
