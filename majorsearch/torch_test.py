import torch
import torch.nn.functional as F
from torch.autograd import grad

from majorsearch.net_work_util import NeuralNetwork

if __name__ == '__main__':
    # tensor0d = torch.tensor(1)
    # tensor1d = torch.tensor([1, 2, 3])
    # tensor2d = torch.tensor([[1, 2, 3], [4, 5, 6]])

    # print(tensor2d)
    # print(tensor2d.shape)
    # reshape ~ view 两者都是重塑张量的方式
    # print(tensor2d.reshape(3, 2))
    # print(tensor2d.view(3, 2))
    # 转置
    # print(tensor2d.T)

    # print(tensor2d.matmul(tensor2d.T))

    # print(tensor2d @ tensor2d.T)

    # floatvec = torch.tensor([1.0, 2.0, 3.0])
    # print(floatvec.dtype)

    # floatvec = tensor1d.to(torch.float32)
    # print(floatvec.dtype)

    # autograd
    # y = torch.tensor([1.0])
    # x1 = torch.tensor([1.1])
    # w1 = torch.tensor([2.2], requires_grad=True)
    # b = torch.tensor([0.0], requires_grad=True)
    #
    # z = x1 * w1 + b
    # a = torch.sigmoid(z)
    #
    # loss = F.binary_cross_entropy(a, y)
    #
    # grad_L_w1 = grad(loss, w1, retain_graph=True)
    # grad_L_b = grad(loss, b, retain_graph=True)
    #
    # print(grad_L_w1)
    # print(grad_L_b)
    #
    # loss.backward()
    # print(w1.grad)
    # print(b.grad)
    # model = NeuralNetwork(50, 3)
    # print(model)

    # num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # print("Total number of trainable model parameters:", num_params)

    # print(model.layers[0].weight)
    # print(model.layers[0].weight.shape)

    torch.manual_seed(123)
    model = NeuralNestwork(50, 3)
    print(model.layers[0].weight)

