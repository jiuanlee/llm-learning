import tiktoken
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from majorsearch.net_work_util import NeuralNetwork, CustomDataset, GPTDatasetV1


def compute_accuracy(model, dataloder):
    model = model.eval()
    correct = 0.0
    total_examples = 0

    for idx, (features, labels) in enumerate(dataloder):
        with torch.no_grad():
            logits = model(features)

        predictions = torch.argmax(logits, dim=1)
        compare = labels == predictions
        correct += torch.sum(compare)
        total_examples += len(compare)
    return (correct / total_examples).item()


def create_dataloader_v1(txt,
                         batch_size=4,
                         max_length=256,
                         stride=128,
                         shuffle=True,
                         drop_last=True,
                         num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )
    return dataloader


if __name__ == '__main__':
    torch.manual_seed(123)
    model = NeuralNetwork(num_inputs=2, num_outputs=2)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.2
    )
    X_train = torch.tensor([
        [-1.2, 3.1],
        [-0.9, 2.9],
        [-0.5, 2.6],
        [2.3, -1.1],
        [2.7, -1.5]
    ])
    y_train = torch.tensor([0, 0, 0, 1, 1])

    X_test = torch.tensor([
        [-0.8, 2.8],
        [2.6, -1.6],
    ])
    y_test = torch.tensor([0, 1])

    train_ids = CustomDataset(X_train, y_train)
    test_ids = CustomDataset(X_test, y_test)
    train_loader = DataLoader(
        dataset=train_ids,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        drop_last=True
    )
    num_epochs = 3
    for epoch in range(num_epochs):
        model.train()
        for batch_idx, (features, labels) in enumerate(train_loader):
            logits = model(features)

            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # print(f"Epoch:{epoch + 1:03d}/{num_epochs:03d}"
            #       f" | Batch {batch_idx:03d}/ {len(train_loader):03d}"
            #       f" | Train Loss:{loss:.2f}")

    print(compute_accuracy(model, train_loader))

    # model.eval()
    # with torch.no_grad():
    #     outputs = model(X_train)
    # print(outputs)

    # torch.set_printoptions(sci_mode=False)
    # probas = torch.softmax(outputs, dim=1)
    # print(probas)
    # predictions = torch.argmax(outputs, dim=1)
    # print(predictions)
    # print(torch.sum(predictions == y_train))
