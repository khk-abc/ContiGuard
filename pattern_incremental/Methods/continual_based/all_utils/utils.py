import os,sys
import numpy as np
from copy import deepcopy
import torch
from tqdm import tqdm

########################################################################################################################

def print_model_report(model):
    print('-'*100)
    print(model)
    print('Dimensions =',end=' ')
    count=0
    for p in model.parameters():
        # print(p.size(),end=' ')
        count+=np.prod(p.size())
    print()
    print('Num parameters = %s'%(human_format(count)))
    print('-'*100)
    return count

def human_format(num):
    magnitude=0
    while abs(num)>=1000:
        magnitude+=1
        num/=1000.0
    return '%.1f%s'%(num,['','K','M','G','T','P'][magnitude])

def print_optimizer_config(optim):
    if optim is None:
        print(optim)
    else:
        print(optim,'=',end=' ')
        opt=optim.param_groups[0]
        for n in opt.keys():
            if not n.startswith('param'):
                print(n+':',opt[n],end=', ')
        print()
    return

########################################################################################################################

def get_model(model):
    return deepcopy(model.state_dict())

def set_model_(model,state_dict):
    model.load_state_dict(deepcopy(state_dict))
    return

def freeze_model(model):
    for param in model.parameters():
        param.requires_grad = False
    return


def activate_model(model):
    for param in model.parameters():
        param.requires_grad = True
    return

########################################################################################################################

def compute_conv_output_size(Lin,kernel_size,stride=1,padding=0,dilation=1):
    return int(np.floor((Lin+2*padding-dilation*(kernel_size-1)-1)/float(stride)+1))

########################################################################################################################

def compute_mean_std_dataset(dataset):
    # dataset already put ToTensor
    mean=0
    std=0
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)
    for image, _ in loader:
        mean+=image.mean(3).mean(2)
    mean /= len(dataset)

    mean_expanded=mean.view(mean.size(0),mean.size(1),1,1).expand_as(image)
    for image, _ in loader:
        std+=(image-mean_expanded).pow(2).sum(3).sum(2)

    std=(std/(len(dataset)*image.size(2)*image.size(3)-1)).sqrt()

    return mean, std

########################################################################################################################

def fisher_matrix_diag(t,x,y,model,criterion,images=None,image_encoder=None,sbatch=20,device=None):
    # Init
    fisher={}
    for n,p in model.named_parameters():
        fisher[n]=0*p.data
    # Compute
    model.train()

    for i in tqdm(range(0,y.size(0),sbatch),desc='Fisher diagonal',ncols=100,ascii=True):
        b=torch.LongTensor(np.arange(i,np.min([i+sbatch,y.size(0)])))
        batch_inputs = {key: x[key][b] for key in x}
        batch_labels = y[b]
        batch_inputs = to_cuda(batch_inputs, device=device)
        batch_labels = to_cuda(batch_labels, device=device)

        # images=torch.autograd.Variable(x[b],volatile=False)
        # target=torch.autograd.Variable(y[b],volatile=False)

        # Forward and backward
        model.zero_grad()

        if images is not None:
            batch_images = {key: images[key][b] for key in images} if image_encoder in ['resnet','vit'] else images[b]
            batch_images = to_cuda(batch_images, device=device)
            outputs = model(batch_inputs, batch_images)
        else:
            outputs = model.forward(batch_inputs)
        loss=criterion(t,outputs[t],batch_labels)
        loss.backward()
        # Get gradients
        for n,p in model.named_parameters():
            if p.grad is not None:
                fisher[n]+=sbatch*p.grad.data.pow(2)
    # Mean
    for n,_ in model.named_parameters():
        fisher[n]=fisher[n]/y.size(0)
        fisher[n]=torch.autograd.Variable(fisher[n],requires_grad=False)
    return fisher




def fisher_matrix_diag_v2(t,loader,model,criterion):
    # Init
    fisher={}
    for n,p in model.named_parameters():
        fisher[n]=0*p.data
    # Compute
    model.train()

    for inputs, labels, tasks, _, batch_llm_input in tqdm(loader, desc='Fisher...'):
        batch_last_hidden_states, _ = model.get_features(inputs)
        bz = batch_last_hidden_states.shape[0]

        # Forward and backward
        model.zero_grad()

        outputs = model.get_logits(batch_last_hidden_states)
        loss=criterion(t,outputs[t],labels)
        loss.backward()
        # Get gradients
        for n,p in model.named_parameters():
            if p.grad is not None:
                fisher[n]+=bz*p.grad.data.pow(2)
    # Mean
    for n,_ in model.named_parameters():
        fisher[n]=fisher[n]/len(loader.dataset)
        fisher[n]=torch.autograd.Variable(fisher[n],requires_grad=False)
    return fisher

########################################################################################################################


########################################################################################################################

def sim_matrix_diag(t,x,y,model,model_old,criterion,images=None,image_encoder=None,sbatch=20,device=None):
    # Init
    for param in model_old.parameters():
        param.requires_grad = True

    sim={}
    for n,p in model.named_parameters():
        sim[n]=0*p.data
    # Compute
    model.train()
    model_old.train()

    for i in tqdm(range(0,y.size(0),sbatch),desc='Sim diagonal',ncols=100,ascii=True):
        b=torch.LongTensor(np.arange(i,np.min([i+sbatch,y.size(0)])))
        batch_inputs = {key: x[key][b] for key in x}
        batch_labels = y[b]
        batch_inputs = to_cuda(batch_inputs, device=device)
        batch_labels = to_cuda(batch_labels, device=device)

        # Forward and backward
        model.zero_grad()
        model_old.zero_grad()

        if images is not None:
            batch_images = {key: images[key][b] for key in images} if image_encoder in ['resnet','vit'] else images[b]
            batch_images = to_cuda(batch_images, device=device)
            outputs = model(batch_inputs, batch_images)
            outputs_old = model_old(batch_inputs, batch_images)
        else:
            outputs = model.forward(batch_inputs)
            outputs_old = model_old.forward(batch_inputs)
        loss=criterion(t,outputs[t],batch_labels)
        loss_old=criterion(t,outputs_old[t],batch_labels)

        loss.backward()
        loss_old.backward()

        # Get gradients
        for (name,param),(_,param_old) in zip(model.named_parameters(),model_old.named_parameters()):
            if param.grad is not None and param_old.grad is not None and "last" not in name:
            # if param.grad is not None and param_old.grad is not None and "images" in name:
                # print(name)
                # print("max: ",param.grad.data.max())
                # print("min: ",param.grad.data.min())

                # sim[name]+=sbatch*torch.norm(param.grad.data-param_old.grad.data,p=2)
                # sim[name] += sbatch * (1 - torch.norm(param.grad.data-param_old.grad.data,p=2))

                # 新样本在旧模型中对应参数的梯度越小，说明该参数对于新样本而言越不用变，因此对于该梯度的正则惩罚就要越大，防止变动
                # sim[name]+=sbatch*(1-(param.grad.data*5).tanh().abs())

                # 新样本在新、旧模型中对应参数的梯度越相似，说明该参数对于新旧模型而言越不用变，因此对于该梯度的正则惩罚就要越大，防止变动
                sim[name]+=sbatch*(1-((param.grad.data-param_old.grad.data)*5).tanh().abs())

                # sim[name]+=sbatch*((param.grad.data*5).tanh().abs())

                # sim[name]+=sbatch*torch.exp(-torch.abs(param.grad.data))
    # Mean
    for n,_ in model.named_parameters():
        sim[n]=sim[n]/y.size(0)
        sim[n]=torch.autograd.Variable(sim[n],requires_grad=False)

    # for param in model_old.parameters():
    #     param.requires_grad = False
    #     model_old.zero_grad()

    return sim

########################################################################################################################

def cross_entropy(outputs,targets,exp=1,size_average=True,eps=1e-5):
    out=torch.nn.functional.softmax(outputs,dim=-1)
    tar=torch.nn.functional.softmax(targets,dim=-1)
    if exp!=1:
        out=out.pow(exp)
        out=out/out.sum(1).view(-1,1).expand_as(out)
        tar=tar.pow(exp)
        tar=tar/tar.sum(1).view(-1,1).expand_as(tar)
    out=out+eps/out.size(1)
    out=out/out.sum(1).view(-1,1).expand_as(out)
    ce=-(tar*out.log()).sum(1)
    if size_average:
        ce=ce.mean()
    return ce

########################################################################################################################

def set_req_grad(layer,req_grad):
    if hasattr(layer,'weight'):
        layer.weight.requires_grad=req_grad
    if hasattr(layer,'bias'):
        layer.bias.requires_grad=req_grad
    return

########################################################################################################################

def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        pass

    try:
        import unicodedata
        unicodedata.numeric(s)
        return True
    except (TypeError, ValueError):
        pass

    return False
########################################################################################################################


import random
import numpy as np
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # some cudnn methods can be random even after fixing the seed unless you tell it to be deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

########################################################################################################################

def to_cuda(item,device):
    if isinstance(item,dict):
        for key in item:
            item[key]=item[key].to(device)
    else:
        item = item.to(device)
    return item

########################################################################################################################
from copy import deepcopy
import random
def get_random_ordered_tasks(tasks,seed):
    random.seed(seed)
    copyed_tasks = deepcopy(tasks)
    random.shuffle(copyed_tasks)
    return copyed_tasks
########################################################################################################################

import json
def read_json_data(file_path):
    with open(file_path,'r',encoding='utf-8') as f:
        datas = json.load(f)

    return datas

########################################################################################################################


########################################################################################################################


def get_model_gradients(module):
    gradients = {}
    for name, param in module.named_parameters():
        if param.grad is not None:
            gradients[name] = param.grad
    return gradients


########################################################################################################################


from sklearn.feature_selection import mutual_info_regression
def mutual_info_computation(source,target):
    """
    :param source: [bz,dim]
    :param target: [bz,dim]
    :return:
    """
    dim = target.shape[1]
    mis = []
    for idx in range(dim):
        mi = mutual_info_regression(source,target[:,idx],n_jobs=5) # list len(mi): dim
        mis.append(mi)
    return mis


########################################################################################################################
import torch.nn as nn
def get_grad(named_params,loss):
    loss.backward(retain_graph=True)
    gradients = {}
    for name,param in named_params:
        gradients[name] = param.grad
    return gradients


def compute_grad_between(inputs, outputs, allow_unused=False):
    first_auto_grad = torch.autograd.grad(outputs,inputs,create_graph=True,grad_outputs=torch.ones_like(outputs), allow_unused=allow_unused)[0]
    two_auto_grad = torch.autograd.grad(first_auto_grad,inputs,retain_graph=True,grad_outputs=torch.ones_like(first_auto_grad), allow_unused=allow_unused)[0]
    return first_auto_grad,two_auto_grad

########################################################################################################################

def rotate_vector_towards(A, B, ratio=1.0):
    # 记录向量 A 的原始模长
    original_norm_A = np.linalg.norm(A)
    # 归一化向量
    A = np.array(A) / original_norm_A
    B = np.array(B) / np.linalg.norm(B)

    # 计算旋转轴
    axis = np.cross(A, B)

    # 计算旋转角度
    cos_angle = np.dot(A, B)
    sin_angle = np.linalg.norm(axis)
    angle = np.arctan2(sin_angle, cos_angle)

    # 归一化旋转轴
    if np.linalg.norm(axis) > 1e-10:
        axis = axis / np.linalg.norm(axis)
    else:
        # 如果旋转轴的模长接近零，说明向量 A 和 B 平行，不需要旋转
        return np.array(A) * original_norm_A

    # 根据比例调整旋转角度
    angle = angle * ratio

    # 构建旋转矩阵
    c = np.cos(angle)
    s = np.sin(angle)
    t = 1 - c
    x, y, z = axis
    rotation_matrix = np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c]
    ])

    # 应用旋转矩阵
    rotated_vector = np.dot(rotation_matrix, A)

    # 恢复向量 A 的原始模长
    rotated_vector = rotated_vector * original_norm_A

    return rotated_vector

########################################################################################################################


import numpy as np
import matplotlib.pyplot as plt


def visualize_gradient_flow(A):
    # 计算矩阵A的梯度
    grad_x, grad_y = np.gradient(A)

    # 创建网格
    x, y = np.meshgrid(np.arange(A.shape[1]), np.arange(A.shape[0]))

    plt.figure(figsize=(8, 6))


    # 绘制等高线
    plt.contourf(x, y, A, cmap='viridis')
    plt.colorbar()


    # 绘制梯度流动
    plt.quiver(x, y, grad_x, grad_y, color='r', alpha=0.5)
    plt.title('Gradient Flow of Matrix A')
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')
    plt.grid(True)


    plt.show(dpi=500)

########################################################################################################################


def kernel_matrix(x, y, kernel_type='rbf', gamma=1.0):
    """计算核矩阵"""
    if kernel_type == 'rbf':
        # 计算样本间的欧氏距离平方
        xx = torch.sum(x * x, dim=1, keepdim=True)
        yy = torch.sum(y * y, dim=1, keepdim=True)
        dist = xx + yy.t() - 2 * torch.matmul(x, y.t())
        # RBF核
        return torch.exp(-gamma * dist)
    elif kernel_type == 'linear':
        return torch.matmul(x, y.t())
    else:
        raise ValueError(f"Unsupported kernel type: {kernel_type}")


def kmm(source_features, target_features, kernel_type='rbf', gamma=1.0, B=10.0, eps=None):
    """
    核均值匹配

    参数:
    - source_features: 源域特征 [n_samples_source, n_features]
    - target_features: 目标域特征 [n_samples_target, n_features]
    - kernel_type: 核函数类型
    - gamma: RBF核参数
    - B: 权重上限
    - eps: 正则化参数，默认使用启发式值
    """
    ns = source_features.shape[0]
    nt = target_features.shape[0]

    # 计算源域样本间的核矩阵
    K = kernel_matrix(source_features, source_features, kernel_type, gamma)

    # 计算源域和目标域样本间的核矩阵
    kappa = torch.sum(kernel_matrix(source_features, target_features, kernel_type, gamma), dim=1)
    kappa = - (ns / nt) * kappa

    # 启发式计算eps
    if eps is None:
        eps = 0.1 * ns / np.sqrt(nt)

    # 构建二次规划问题: min 1/2 alpha^T K alpha + kappa^T alpha
    # 约束: |alpha_i| <= B, sum(alpha) = ns
    # 使用拉格朗日乘子法求解

    # 初始化权重
    alpha = torch.ones(ns, device=source_features.device)

    # 迭代求解
    max_iter = 1000
    for _ in range(max_iter):
        alpha_old = alpha.clone()

        # 计算梯度
        grad = K @ alpha + kappa

        # 更新权重
        alpha = alpha - 0.01 * grad  # 简单的梯度下降

        # 应用约束
        alpha = torch.clamp(alpha, 0, B)
        alpha = alpha * (ns / torch.sum(alpha))

        # 检查收敛性
        if torch.norm(alpha - alpha_old) < 1e-6:
            break

    return alpha


def mmd(source_features, target_features, kernel_type='rbf', gamma=1.0):
    """
    计算最大均值差异

    参数:
    - source_features: 源域特征 [n_samples_source, n_features]
    - target_features: 目标域特征 [n_samples_target, n_features]
    - kernel_type: 核函数类型
    - gamma: RBF核参数
    """
    ns = source_features.shape[0]
    nt = target_features.shape[0]

    # 计算核矩阵
    K_ss = kernel_matrix(source_features, source_features, kernel_type, gamma)
    K_st = kernel_matrix(source_features, target_features, kernel_type, gamma)
    K_tt = kernel_matrix(target_features, target_features, kernel_type, gamma)

    # 计算MMD
    mmd_value = torch.sum(K_ss) / (ns * ns)
    mmd_value += torch.sum(K_tt) / (nt * nt)
    mmd_value -= 2 * torch.sum(K_st) / (ns * nt)

    return mmd_value


def tca(source_features, target_features, kernel_type='rbf', gamma=1.0, mu=1.0, n_components=1):
    """
    迁移成分分析

    参数:
    - source_features: 源域特征 [n_samples_source, n_features]
    - target_features: 目标域特征 [n_samples_target, n_features]
    - kernel_type: 核函数类型
    - gamma: RBF核参数
    - mu: 正则化参数
    - n_components: 降维后的维度
    """
    X = torch.cat([source_features, target_features], dim=0)
    n, m = X.shape
    ns, nt = source_features.shape[0], target_features.shape[0]

    # 构建MMD矩阵L
    labels = torch.cat([
        torch.ones(ns, device=X.device) / ns,
        -torch.ones(nt, device=X.device) / nt
    ])
    L = torch.outer(labels, labels)

    # 计算核矩阵
    K = kernel_matrix(X, X, kernel_type, gamma)

    # 中心矩阵
    H = torch.eye(n, device=X.device) - torch.ones(n, n, device=X.device) / n

    # 求解广义特征值问题
    # 这里使用特征值分解代替求解广义特征值问题，等价于求解 (K L K + mu I)^(-1) K H K
    A = K @ L @ K + mu * torch.eye(n, device=X.device)
    B = K @ H @ K

    # 计算A的逆
    A_inv = torch.inverse(A)

    # 计算特征值和特征向量
    try:
        # 尝试使用eigh函数（要求矩阵是对称的）
        eigenvalues, eigenvectors = torch.linalg.eigh(A_inv @ B)
    except:
        # 如果矩阵不对称，使用更一般的eig函数
        eigenvalues, eigenvectors = torch.linalg.eig(A_inv @ B)
        eigenvalues = eigenvalues.real
        eigenvectors = eigenvectors.real

    # 选择前n_components个特征向量
    idx = torch.argsort(eigenvalues, descending=True)
    W = eigenvectors[:, idx[:n_components]]

    # 特征映射
    Z = K @ W

    # 返回映射后的特征
    Z_source, Z_target = Z[:ns], Z[ns:]
    return Z_source, Z_target
########################################################################################################################


def mobius_add(u: torch.Tensor, v: torch.Tensor, c: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """
    在庞加莱球模型中执行莫比乌斯加法

    参数:
    u, v: 庞加莱球中的向量，形状为(batch_size, dim)
    c: 双曲空间的曲率，默认为1.0
    eps: 数值稳定性的小常数

    返回:
    w: 莫比乌斯加法结果，形状为(batch_size, dim)
    """
    # 计算内积和范数
    u_sqnorm = torch.sum(u * u, dim=-1, keepdim=True).clamp_min(eps)
    v_sqnorm = torch.sum(v * v, dim=-1, keepdim=True).clamp_min(eps)
    uv_dot = torch.sum(u * v, dim=-1, keepdim=True).clamp_min(eps)

    # 莫比乌斯加法公式的分子
    numerator = (1 + 2 * c * uv_dot + c * v_sqnorm) * u + (1 - c * u_sqnorm) * v

    # 分母
    denominator = 1 + 2 * c * uv_dot + c ** 2 * u_sqnorm * v_sqnorm

    # 防止除零
    w = numerator / denominator.clamp_min(eps)
    return w
########################################################################################################################

def euclidean_to_poincare(x: torch.Tensor, c: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """
    将欧氏空间向量转换为庞加莱球模型中的向量

    参数:
    x: 欧氏空间向量，形状为(batch_size, dim)
    c: 双曲空间的曲率，默认为1.0
    eps: 数值稳定性的小常数

    返回:
    u: 庞加莱球模型中的向量，形状为(batch_size, dim)
    """
    c = torch.tensor(c).type_as(x)
    norm = torch.norm(x, p=2, dim=1, keepdim=True).clamp_min(eps)
    max_norm = (1.0 - eps) / torch.sqrt(c)
    x = x.clamp_max(max_norm)

    # 庞加莱球映射公式
    factor = torch.tanh(torch.sqrt(c) * norm / 2.0) / (torch.sqrt(c) * norm)
    u = factor * x
    return u

########################################################################################################################






if __name__ == '__main__':
    from time import time
    x=torch.rand(32,768,requires_grad=True)
    y=torch.rand(32,768,requires_grad=True)+torch.pow(x,3)

    auto_grad = torch.autograd.grad(y, x, create_graph=True, grad_outputs=torch.ones_like(y))[0]
    print(auto_grad)

    first_auto_grad,two_auto_grad = compute_grad_between(inputs=x,outputs=y)

    print(first_auto_grad,two_auto_grad)

    # start=time()
    # mis = mutual_info_computation(source=x,target=y)
    # print(mis)
    # end=time()
    # print(end-start)


