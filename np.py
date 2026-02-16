import torch
import numpy as np
data = (2,3,)  # 2 = y 3 = x
number = torch.tensor([[1,2,3],
                       [4,5,6]])
ones = torch.ones(data)  # 全一
zero = torch.zeros(data)  # 全零
rand = torch.rand(data)  # 随机
t1 = torch.cat([number,ones,zero,rand], dim=1)
print(f"正常张量：{number}")
print("="*20)
print(f"全一张量：{ones}")
print("="*20)
print(f"全零张量：{zero}")
print("="*20)
print(f"随机张量：{rand}")
print("="*20)
print(f"类型：{number.dtype}")
print("="*20)
print(f"存储地点：{number.device}")
print("="*20)
print(f"连接：{t1}")
print("="*20)
print(f"平方：{number.mul(number)}")
print("="*20)
print(f"变换：{number.T}")
print("="*20)
print(f"正常*变换：{number @ number.T}")
print("="*20)
print(f"加法：{rand.add_(5)}")
print("="*20)
print(f"变换成numpy数组：{number.numpy()}")