import torch
from torch.utils.data import DataLoader

from majorsearch.net_work_util import CustomDataset
from majorsearch.torch_test import NeuralNetwork

# 神经网络测试

if __name__ == '__main__':
    torch.manual_seed(123)
    model = NeuralNetwork(50, 3)
    # print(model.layers[0].weight)
    X = torch.rand((1, 50))

    print(torch.cuda.is_available())
    # Addmm代表的是矩阵乘法(mm)后接加法(Add)的组合运算。
    # out = model(X)
    # print(out)

    # 当使用模型进行推理（比如做出预测）而不是训练时，
    # 最好的做法是使用torch.no_grad()上下文管理器，节省资源
    # with torch.no_grad():
    #     out = torch.softmax(model(X), dim=1)
    # print(out)

    # 为预测结果计算类别成员概率，那么就需要显式调用softmax函数
    # with torch.no_grad():
    #     out = torch.softmax(model(X), dim=1)
    # print(out)

    # X_train = torch.tensor([
    #     [-1.2, 3.1],
    #     [-0.9, 2.9],
    #     [-0.5, 2.6],
    #     [2.3, -1.1],
    #     [2.7, -1.5]
    # ])
    # y_train = torch.tensor([0, 0, 0, 1, 1])
    #
    # X_test = torch.tensor([
    #     [-0.8, 2.8],
    #     [2.6, -1.6],
    # ])
    # y_test = torch.tensor([0, 1])
    #
    # train_ids = CustomDataset(X_train, y_train)
    # test_ids = CustomDataset(X_test, y_test)
    # # print(len(train_ids))
    #
    # torch.manual_seed(123)
    # train_loader = DataLoader(
    #     dataset=train_ids,
    #     batch_size=2,
    #     shuffle=True,
    #     num_workers=0,
    #     drop_last=True
    # )
    #
    # test_loader = DataLoader(
    #     dataset=test_ids,
    #     batch_size=2,
    #     shuffle=False,
    #     num_workers=0
    # )
    #
    # for idx, (x, y) in enumerate(train_loader):
    #     print(f"Batch {idx + 1}:", x, y)
    #
    # for idx, (x, y) in enumerate(test_loader):
    #     print(f"Batch {idx + 1}:", x, y)
