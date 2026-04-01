import torch
import torch.nn as nn
import torch.nn.functional as F

class Decouple(nn.Module):
    def __init__(self, de_num=6):
        super(Decouple, self).__init__()

        self.decouple = nn.ModuleList()
        self.de_num = de_num
        for _ in range(de_num):
            self.decouple.append(
                nn.Sequential(
                    nn.Linear(768,
                              768, bias=True),
                    nn.Tanh(),
                    nn.Dropout(0.5),
                    nn.Linear(768, 768, bias=True)
                )
            )

        self.restruct = nn.Sequential(
            nn.Linear(self.de_num,
                      self.de_num//2, bias=True),
            nn.Tanh(),
            nn.Dropout(0.5),
            nn.Linear(self.de_num//2, 1, bias=True)
        )


    def forward(self, features):
        decoupled_features = []
        for idx in range(self.de_num):
            decoupled_features.append(self.decouple[idx](features))
        decoupled_features = torch.stack(decoupled_features,dim=-1) # bz,dim,de_num
        debouple_loss = orthogonal_constraint_loss(decoupled_features)

        restructed_features = self.restruct(decoupled_features).squeeze(dim=-1) # bz,dim,1->bz,dim
        restructed_loss = F.mse_loss(restructed_features, features)

        total_loss = debouple_loss + restructed_loss

        return decoupled_features,restructed_features,total_loss

def orthogonal_constraint_loss(x):
    """
    计算 x 的正交约束损失
    :param x: 形状为 [bz, dim, num] 的张量
    :return: 正交约束损失
    """
    bz, dim, num = x.shape
    loss = 0
    for i in range(bz):
        # 取出当前批次的矩阵
        mat = x[i]
        # 计算矩阵的转置与自身的乘积
        mat_product = torch.matmul(mat.T, mat)
        # 创建单位矩阵
        identity = torch.eye(num, device=x.device)
        # 计算损失（Frobenius 范数的平方）
        loss += torch.norm(mat_product - identity,p=2)
    # 平均损失
    loss = loss / bz
    return loss
