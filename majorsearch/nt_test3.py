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
    # with open("the-verdict.txt", "r", encoding="utf-8") as f:
    #     raw_text = f.read()
    # dataloader = create_dataloader_v1(raw_text,
    #                                   batch_size=8,
    #                                   max_length=4,
    #                                   stride=4,
    #                                   shuffle=False)
    # data_iter = iter(dataloader)
    # first_batch = next(data_iter)
    # print(first_batch)

    # second_batch = next(data_iter)
    # print(second_batch)

    input_ids = torch.tensor([2, 3, 5, 1])
    vocab_size = 6
    output_dim = 3
    torch.manual_seed(123)
    embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
    # print(embedding_layer.weight)

    print(embedding_layer(torch.tensor([3])))

    print(embedding_layer(input_ids))



