import torch
import torch.nn.functional as F
from torch.autograd import grad

print("CUDA available:", torch.cuda.is_available())
print("MPS available:", torch.backends.mps.is_available())

tensor0d = torch.tensor(1)
tensor1d = torch.tensor([1,2,3])
tensor2d = torch.tensor([[1,2,3],[4,5,6]])
tensor3d = torch.tensor([[[1.0,2],[3,4]],[[5,6],[7,8]]])

print(tensor2d.shape)
print(tensor2d.view(3,2))
print(tensor2d)


print(tensor2d.matmul(tensor2d.T))

y = torch.tensor([1.0])
x1 = torch.tensor([1.1])
w1 = torch.tensor([2.2], requires_grad=True)
b = torch.tensor([0.0], requires_grad=True)
z = x1*w1 + b
a = torch.sigmoid(z)
loss = F.binary_cross_entropy(a,y)
loss.backward()
print(w1.grad)
print(b.grad)

