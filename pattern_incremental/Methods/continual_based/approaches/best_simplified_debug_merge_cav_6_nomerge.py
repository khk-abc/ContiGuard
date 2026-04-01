import os, sys

import ot
from torch.nn import ModuleList, Linear

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(os.getcwd()))))

import torch
from torch.utils.data import DataLoader
from dataloaders.dataloader_llm import ForrunDataset, collate_fn
from tqdm import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from all_utils import utils
import numpy as np
from copy import deepcopy
import torch.nn.functional as F
from pprint import pprint
import shap
from sklearn.cluster import KMeans
import time
from models import mutual_information
import torch.nn as nn
from captum.attr import IntegratedGradients
from models.DetectorForAnalyzer import DetectorForAnalyzer
from captum.attr import (
    GradientShap,
    DeepLift,
    DeepLiftShap,
    IntegratedGradients,
    LayerConductance,
    NeuronConductance,
    NoiseTunnel,
    NeuronIntegratedGradients
)
from transformers import BertTokenizer, BertModel
from models.decouple import Decouple
from scipy.signal import convolve2d, convolve

from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve


def gaussian_kernel_1d(size, sigma, normalize=True):
    """
    生成一维高斯核

    参数:
    - size: 核的大小（奇数）
    - sigma: 高斯分布的标准差
    - normalize: 是否归一化，使核的总和为1

    返回:
    - 一维高斯核张量 [size]
    """
    # 确保核大小是奇数
    if size % 2 == 0:
        raise ValueError("核大小必须为奇数，以确保有一个中心位置。")

    # 生成坐标
    center = size // 2
    x = torch.arange(size) - center

    # 计算高斯核
    kernel = torch.exp(-x ** 2 / (2 * sigma ** 2))

    # 归一化
    if normalize:
        kernel = kernel / kernel.sum()

    return kernel


def conv_along_dim(x, kernel):
    """
    在 [batch_size, dim] 张量的 dim 维度上应用指定卷积核

    参数:
        x: 输入张量 [batch_size, dim]
        kernel: 卷积核 [kernel_size]
    返回:
        卷积结果 [batch_size, dim]
    """
    # 1. 调整维度：[batch_size, dim] → [batch_size, 1, dim]
    x_reshaped = x.unsqueeze(1)  # [batch_size, 1, dim]

    # [kernel_size] → [1, 1, kernel_size]
    kernel = kernel.unsqueeze(0).unsqueeze(1)

    # 2. 应用卷积（在dim维度上）
    output = F.conv1d(x_reshaped, kernel, padding="same")  # [batch_size, 1, dim]

    return output.squeeze(1)  # [batch_size, dim]



def compute_sim_between_samples(a,b,window_size=5):
    # 计算point-wise差异（使用均方误差）
    diff = (a - b) ** 2

    # kernel = torch.ones(window_size) / (window_size ** 2)
    kernel = gaussian_kernel_1d(window_size, sigma=1).to(a.device)
    local_diff = conv_along_dim(x=diff,kernel=kernel)

    # 归一化到 [0,1]
    sigma = torch.std(local_diff,dim=-1,keepdim=True)  # 自动设置sigma为差异的标准差
    return torch.exp(torch.divide(-local_diff ** 2, (2 * sigma ** 2 + 1e-12)))


class CombineAttention(nn.Module):
    def __init__(self):
        super(CombineAttention, self).__init__()
        self.attention_projection = nn.Sequential(
            nn.Linear(768,768),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(768,768)
        )

    def forward(self,slm_fea,llm_fea,noised=True):
        """
        :param slm_fea: [bz,dim]
        :param llm_fea: [bz,dim]
        :return:
        """
        scores = self.attention_projection(compute_sim_between_samples(a=slm_fea,b=llm_fea,window_size=5))
        scores = torch.sigmoid(scores) # bz,dim
        combine_fea = torch.div((slm_fea + llm_fea * scores), 1+scores)

        return combine_fea





class Appr(object):
    def __init__(self, model, configs, **kwargs):


        self.model = model
        self.model_old = None

        self.configs = configs

        self.lr_min = self.configs['lr_min']
        self.lr_factor = self.configs['lr_factor']

        if self.configs['combine_method']=='attention':
            self.model.add_module("combine_attention",CombineAttention().to(self.configs['device']))


        self.optimizer, self.classifier_optimizer = self.get_base_optimizer()

        self.cross = torch.nn.CrossEntropyLoss()

        self.explainer = None
        self.explainer_old = None

        self.memory_size = self.configs['memory_size']

        self.memory_samples = {}

        self.abbr_method = self.configs['abbr_method']


    def get_metrics(self, preds, trues, average='weighted'):
        f1 = f1_score(y_pred=preds, y_true=trues, average=average)
        precision = precision_score(y_pred=preds, y_true=trues, average=average)
        recall = recall_score(y_pred=preds, y_true=trues, average=average)
        acc = accuracy_score(y_pred=preds, y_true=trues)

        return {
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "acc": acc
        }

    def get_base_optimizer(self, model=None, lr=None, classifier_lr=None):
        if model is None:
            model = self.model

        if lr is None:
            lr = self.configs['lr']

        if classifier_lr is None:
            classifier_lr = self.configs['classifier_lr']

        optimizer = torch.optim.AdamW([p for n, p in model.named_parameters() if 'lastout' not in n], lr=lr)

        classifier_optimizer = torch.optim.AdamW([p for n, p in model.named_parameters() if 'lastout' in n],
                                                 lr=classifier_lr)

        return optimizer, classifier_optimizer


    def train(self, current_t, train_loader, valid_loader):

        torch.cuda.empty_cache()

        pure_train_dataset = deepcopy(train_loader.dataset)

        memoryloder = None
        if current_t > 0 and self.memory_samples:
            print("重复前数据集数量：", len(train_loader.dataset))
            all_memory_inputs = []
            all_memory_labels = []
            all_memory_tasks = []
            combined_train_inputs = deepcopy(train_loader.dataset.xdatas)
            combined_train_labels = deepcopy(train_loader.dataset.ydatas)
            combined_train_tasks = deepcopy(train_loader.dataset.tasks)

            # TODO: for llm features
            all_memory_llm_features = []
            all_memory_llm_input = []
            combined_train_llm_features = deepcopy(train_loader.dataset.llm_features)
            combined_train_llm_input = deepcopy(train_loader.dataset.llm_input)

            for pt in range(current_t):
                for inputs, labels, tasks, llm_features, llm_input in self.memory_samples[pt]:
                    assert tasks == pt
                    # 将回放样本掺入到当前任务的数据集中
                    combined_train_inputs.extend(
                        [deepcopy(inputs) for _ in range(self.configs['memory_repeat'])])
                    combined_train_labels.extend(
                        [deepcopy(labels) for _ in range(self.configs['memory_repeat'])])
                    combined_train_tasks.extend([deepcopy(tasks) for _ in range(self.configs['memory_repeat'])])

                    all_memory_inputs.append(inputs)
                    all_memory_labels.append(labels)
                    all_memory_tasks.append(pt)

                    # TODO: for llm features
                    combined_train_llm_input.extend(
                        [deepcopy(llm_input) for _ in range(self.configs['memory_repeat'])])
                    combined_train_llm_features.extend(
                        [deepcopy(llm_features) for _ in range(self.configs['memory_repeat'])])
                    all_memory_llm_features.append(llm_features)
                    all_memory_llm_input.append(llm_input)

            combined_train_dataset = ForrunDataset(xdatas=combined_train_inputs,
                                                   ydatas=combined_train_labels,
                                                   tasks=combined_train_tasks,
                                                   llm_features=combined_train_llm_features,
                                                   llm_input=combined_train_llm_input)

            del train_loader

            train_loader = DataLoader(
                dataset=combined_train_dataset,
                batch_size=self.configs['batch_size'],
                drop_last=False,
                shuffle=True,
                collate_fn=lambda x: collate_fn(x, device=self.configs['device']),
                num_workers=0
            )
            print("重复后数据集数量：", len(train_loader.dataset))

            # 将所有回放样本单独进行回放微调
            memorydataset = ForrunDataset(xdatas=all_memory_inputs, ydatas=all_memory_labels,
                                          tasks=all_memory_tasks,
                                          llm_features=all_memory_llm_features, llm_input=all_memory_llm_input
                                          )
            memoryloder = DataLoader(
                dataset=memorydataset,
                batch_size=self.memory_size,
                drop_last=False,
                shuffle=True,
                collate_fn=lambda x: collate_fn(x, device=self.configs['device']),
                num_workers=0
            )

        self.train_model_stream(current_t=current_t,
                                train_loader=train_loader,
                                valid_loader=valid_loader,
                                memoryloder=memoryloder
                                )

        # 存储回放样例
        if self.memory_size > 0:
            self.memory_samples[current_t] = self.get_memory(current_t=current_t, dataset=pure_train_dataset,
                                                             model=self.model, method=self.configs['memory_method'])

    def get_all_shap(self,model,loader):
        overall_non_import_mask = None
        for inputs, labels, tasks, _, batch_llm_input in tqdm(loader, desc='Getting shaps...'):
            with torch.no_grad():
                batch_last_hidden_states, _ = model.get_features(inputs)
                shap_values = self.get_ig_abbr(
                    classifiers=model.classifiers,
                    features=batch_last_hidden_states.detach(),
                    tasks=tasks,
                    method=self.abbr_method
                )
                non_import_mask, import_mask = self.get_mask_for_importance(shap_values=shap_values)
                if overall_non_import_mask is None:
                    overall_non_import_mask = torch.all(non_import_mask, dim=0, keepdim=True)  # [1,dim]
                else:
                    non_import_mask = overall_non_import_mask & non_import_mask
                    overall_non_import_mask = overall_non_import_mask & torch.all(non_import_mask, dim=0, keepdim=True)

        return overall_non_import_mask


    def train_model_stream(self, current_t, train_loader, valid_loader, memoryloder):
        best_loss = np.inf
        best_acc = 0.
        best_slm_acc = 0.
        best_model = utils.get_model(self.model)

        patience = self.configs['patience']
        lr_patience = self.configs['lr_patience']
        lr = self.configs['lr']
        classifier_lr = self.configs['classifier_lr']

        self.optimizer, self.classifier_optimizer = self.get_base_optimizer()

        for epoch in range(self.configs['nepochs']):
            start_time = time.time()
            if patience >= 0:
                self.train_epoch(current_t, train_loader,
                                 use_unlearn=((epoch + 1) % self.configs['shap_freq'] == 0),
                                 memoryloader=memoryloder)

                if memoryloder is not None and (epoch + 1) % self.configs['memory_train_freq'] == 0:
                    ##################################################################
                    print("training on memory dataset")
                    self.train_memory_epoch(current_t=current_t,
                                            memoryloder=memoryloder,
                                            use_unlearn=((epoch + 1) % self.configs['shap_freq'] == 0),
                                            prev_non_import_mask=None
                                            )
                    ##################################################################
                train_metric = self.eval(current_t=current_t, valid_loader=train_loader)

                end_time = time.time()

                valid_metrics = self.eval(current_t=current_t, valid_loader=valid_loader)
                print(
                    "|E-{:3d} time={:5.1f}s| Train: loss={:.3f}, acc={:5.1f}% |".format(
                        epoch,
                        (end_time - start_time),
                        train_metric['loss'],
                        100 * train_metric['acc'],
                    ), end=' ')
                print('Valid: loss={:.3f}, acc={:5.1f}% |'.format(valid_metrics['loss'],100 * valid_metrics['acc'],),end='')


                if valid_metrics['acc'] > best_acc and (valid_metrics['slm_acc'] >= (0.78 if self.configs['sample_rate']==1.0 else 0.7)):
                    best_acc = valid_metrics['acc']
                    best_slm_acc = valid_metrics['slm_acc']
                    patience = self.configs['patience']
                    lr_patience = self.configs['lr_patience']
                    best_model = utils.get_model(self.model)

                    print(' *', end='')
                elif (valid_metrics['acc'] == best_acc) and (valid_metrics['slm_acc'] > best_slm_acc):
                    best_acc = valid_metrics['acc']
                    best_slm_acc = valid_metrics['slm_acc']
                    patience = self.configs['patience']
                    lr_patience = self.configs['lr_patience']
                    best_model = utils.get_model(self.model)

                    print(' *', end='')
                else:
                    # for training early stop
                    patience -= 1

                    # for learning rate
                    lr_patience -= 1
                    if lr_patience <= 0:
                        lr /= self.lr_factor
                        classifier_lr /= self.lr_factor
                        lr_patience = self.configs['lr_patience']
                        self.optimizer, self.classifier_optimizer = self.get_base_optimizer(lr=lr,
                                                                                            classifier_lr=classifier_lr)
                print()
            else:
                break

        torch.cuda.empty_cache()

        # 导入最佳模型
        utils.set_model_(self.model, best_model)

        self.model_old = deepcopy(self.model)
        self.model_old.eval()
        utils.freeze_model(self.model_old)


    def combine_features(self,slm_features, llm_features, method = 'vanilla', model=None, noised=True):
        if method == 'vanilla':
            combined_features = (self.configs['combine_alpha'] * slm_features +
                                 (1 - self.configs['combine_alpha']) * llm_features)
        elif method == "poincare":
            combined_features = utils.mobius_add(utils.euclidean_to_poincare(slm_features),
                                                 utils.euclidean_to_poincare(llm_features))
        elif method == 'attention':
            assert model is not None
            combined_features = model.combine_attention(slm_fea=slm_features,llm_fea=llm_features,noised=noised)
        elif method == 'tca':
            source_features = slm_features
            target_features = llm_features
            n_features = source_features.shape[1]

            # 计算MMD
            mmd_before = utils.mmd(source_features, target_features)
            print("mmd before:", mmd_before)

            # 使用TCA进行特征迁移
            z_source, z_target = utils.tca(source_features, target_features, n_components=n_features)

            print(source_features.shape,target_features.shape,z_source.shape,z_target.shape)

            # 迁移后的MMD
            mmd_after = utils.mmd(z_source, z_target)
            print("mmd after:", mmd_after)

            combined_features = self.configs['combine_alpha'] * z_source + (
                    1 - self.configs['combine_alpha']) * z_target
        elif method == 'no':
            combined_features = slm_features
        else:
            raise NotImplementedError

        return combined_features



    def get_replay_loss(self,memoryloder):
        total_loss = 0.
        for batch_inputs, batch_labels, batch_tasks, _, batch_llm_input in memoryloder:
            batch_last_hidden_states, _ = self.model.get_features(batch_inputs)

            slm_kl_loss = 0.
            llm_kl_loss = 0.
            combine_kl_loss = 0.
            # 回放
            if self.configs['use_kl_loss']:
                old_batch_last_hidden_states, _ = self.model_old.get_features(batch_inputs)
                sims = compute_cos_sim(batch_last_hidden_states, old_batch_last_hidden_states)
                sims = F.softmax(sims, dim=-1)
                diag_sims = torch.diag(sims)
                slm_kl_loss = -torch.log(diag_sims).mean()
            ###############################################################################


            if self.configs['combine_method']!='no':
                llm_batch_last_hidden_states, _ = self.model.get_features(batch_llm_input)

                combined_features = self.combine_features(slm_features=batch_last_hidden_states,
                                                          llm_features=llm_batch_last_hidden_states,
                                                          method=self.configs['combine_method'],
                                                          model=self.model,
                                                          noised=True)

                ###############################################################################
                # 回放
                if self.configs['llm_kl']:
                    old_llm_batch_last_hidden_states, _ = self.model_old.get_features(batch_llm_input)
                    llm_sims = compute_cos_sim(llm_batch_last_hidden_states, old_llm_batch_last_hidden_states)
                    llm_sims = F.softmax(llm_sims, dim=-1)
                    llm_diag_sims = torch.diag(llm_sims)
                    llm_kl_loss = -torch.log(llm_diag_sims).mean()

                if self.configs['combine_kl']:
                    old_batch_last_hidden_states, _ = self.model_old.get_features(batch_inputs)
                    old_llm_batch_last_hidden_states, _ = self.model_old.get_features(batch_llm_input)
                    old_combined_features = self.combine_features(slm_features=old_batch_last_hidden_states,
                                                                  llm_features=old_llm_batch_last_hidden_states,
                                                                  method=self.configs['combine_method'],
                                                                  model=self.model_old,
                                                                  noised=False)

                    combine_sims = compute_cos_sim(combined_features, old_combined_features)
                    combine_sims = F.softmax(combine_sims, dim=-1)
                    combine_diag_sims = torch.diag(combine_sims)
                    combine_kl_loss = -torch.log(combine_diag_sims).mean()
                ###############################################################################

            total_loss += (slm_kl_loss+llm_kl_loss+combine_kl_loss)* self.configs['kl_alpha']

        total_loss = total_loss/len(memoryloder)

        return total_loss




    def train_memory_epoch(self, current_t, memoryloder, use_unlearn=False, prev_non_import_mask=None):
        self.model.train()

        for batch_inputs, batch_labels, batch_tasks, _, batch_llm_input in tqdm(memoryloder, desc="Training..."):
            batch_last_hidden_states, _ = self.model.get_features(batch_inputs)
            ##############################################################################
            slm_cls_loss = 0.
            if self.configs['slm_cls']:
                slm_logits = self.model.get_logits(batch_last_hidden_states)
                slm_logit = []
                for idx, t in enumerate(batch_tasks):  # idx是样本索引，t是任务索引
                    slm_logit.append(slm_logits[t][idx])  # 768
                slm_logit = torch.stack(slm_logit, dim=0)  # bz, 768
                slm_cls_loss = self.cross(slm_logit, batch_labels)
            ##############################################################################
            # 回放
            slm_kl_loss = 0.
            if self.configs['use_kl_loss']:
                old_batch_last_hidden_states, _ = self.model_old.get_features(batch_inputs)
                sims = compute_cos_sim(batch_last_hidden_states, old_batch_last_hidden_states)
                sims = F.softmax(sims, dim=-1)
                diag_sims = torch.diag(sims)
                slm_kl_loss = -torch.log(diag_sims).mean()
            ###############################################################################

            cls_loss = 0.
            llm_cls_loss = 0.
            llm_kl_loss = 0.
            combine_kl_loss = 0.
            if self.configs['combine_method']!='no':
                llm_batch_last_hidden_states, _ = self.model.get_features(batch_llm_input)

                combined_features = self.combine_features(slm_features=batch_last_hidden_states,
                                                          llm_features=llm_batch_last_hidden_states,
                                                          method=self.configs['combine_method'],
                                                          model=self.model,
                                                          noised=True)
                ###############################################################################
                # 分类
                logits = self.model.get_logits(combined_features)
                outputs = []
                for idx, t in enumerate(batch_tasks):
                    outputs.append(logits[t][idx])  # 768
                outputs = torch.stack(outputs, dim=0)  # bz, 768
                cls_loss = self.cross(outputs, batch_labels)
                ##############################################################################
                if self.configs['llm_cls']:
                    llm_logits = self.model.get_logits(llm_batch_last_hidden_states)
                    llm_logit = []
                    for idx, t in enumerate(batch_tasks):  # idx是样本索引，t是任务索引
                        llm_logit.append(llm_logits[t][idx])  # 768
                    llm_logit = torch.stack(llm_logit, dim=0)  # bz, 768
                    llm_cls_loss = self.cross(llm_logit, batch_labels)
                ##############################################################################

                ###############################################################################
                # 回放
                if self.configs['llm_kl']:
                    old_llm_batch_last_hidden_states, _ = self.model_old.get_features(batch_llm_input)
                    sims = compute_cos_sim(llm_batch_last_hidden_states, old_llm_batch_last_hidden_states)
                    sims = F.softmax(sims, dim=-1)
                    diag_sims = torch.diag(sims)
                    llm_kl_loss = -torch.log(diag_sims).mean()

                if self.configs['combine_kl']:
                    old_batch_last_hidden_states, _ = self.model_old.get_features(batch_inputs)
                    old_llm_batch_last_hidden_states, _ = self.model_old.get_features(batch_llm_input)
                    old_combined_features = self.combine_features(slm_features=old_batch_last_hidden_states,
                                                                  llm_features=old_llm_batch_last_hidden_states,
                                                                  method=self.configs['combine_method'],
                                                                  model=self.model_old,
                                                                  noised=False)

                    sims = compute_cos_sim(combined_features, old_combined_features)
                    sims = F.softmax(sims, dim=-1)
                    diag_sims = torch.diag(sims)
                    combine_kl_loss = -torch.log(diag_sims).mean()
                ###############################################################################


            total_loss = (cls_loss +
                          slm_cls_loss * self.configs['slm_cls_alpha'] + llm_cls_loss * self.configs['llm_cls_alpha'] +
                          (slm_kl_loss+llm_kl_loss+combine_kl_loss)* self.configs['kl_alpha'])

            # Backward
            self.optimizer.zero_grad()
            self.classifier_optimizer.zero_grad()

            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.configs['clipgrad'])
            self.optimizer.step()
            self.classifier_optimizer.step()


    def get_ig_abbr(self, classifiers, tasks, features, method='ig'):
        abbrs0 = []
        abbrs1 = []
        features = deepcopy(features.detach())

        if isinstance(classifiers, list):
            classifiers = [deepcopy(m).eval() for m in classifiers]
        else:
            classifiers = deepcopy(classifiers).eval()

        with torch.no_grad():
            for bz, t in enumerate(tasks):
                if method == 'ig':
                    ig = IntegratedGradients(classifiers[t])
                elif method == 'shap':
                    ig = GradientShap(classifiers[t])
                elif method == 'lift':
                    ig = DeepLift(classifiers[t])
                elif method == 'liftshap':
                    ig = DeepLiftShap(classifiers[t])
                else:
                    ig = IntegratedGradients(classifiers[t])
                abbr_0, _ = ig.attribute(
                    inputs=features[bz].unsqueeze(dim=0),
                    baselines=torch.zeros_like(features[bz].unsqueeze(dim=0)),
                    target=0,
                    return_convergence_delta=True
                )  # dim
                abbrs0.append(abbr_0)

                abbr_1, _ = ig.attribute(
                    inputs=features[bz].unsqueeze(dim=0),
                    baselines=torch.zeros_like(features[bz].unsqueeze(dim=0)),
                    target=1,
                    return_convergence_delta=True
                )
                abbrs1.append(abbr_1)

            abbrs0 = torch.cat(abbrs0, dim=0)
            abbrs1 = torch.cat(abbrs1, dim=0)

        return [abbrs0, abbrs1]

    def get_mask_for_importance(self, shap_values):
        pos_0_pos_1 = (shap_values[0] > 0) & (shap_values[1] > 0)
        neg_0_neg_1 = (shap_values[0] < 0) & (shap_values[1] < 0)
        pos_0_neg_1 = (shap_values[0] > 0) & (shap_values[1] < 0)
        neg_0_pos_1 = (shap_values[0] < 0) & (shap_values[1] > 0)
        non_import_mask = pos_0_pos_1 | neg_0_neg_1  # bz,dim
        import_mask = pos_0_neg_1 | neg_0_pos_1
        return non_import_mask, import_mask

    def generate_random_array_torch(self, size, p):
        """
        此函数使用 torch 以指定概率生成 0 和 1 组成的随机数组。
        :param p: 生成 1 的概率
        :param size: 数组的尺寸
        :return: 生成的随机数组
        """
        # torch.rand 生成 [0, 1) 之间的随机数
        random_numbers = torch.rand(size)
        # 使用 torch.where 来决定元素是 0 还是 1
        result_array = torch.where(random_numbers < p, torch.tensor(1), torch.tensor(0))
        # return result_array
        return result_array.bool() # TODO: 2025-07-06: ADD BOOL(), 修改bug

    def get_unlearn_shap(self, model, features, tasks, non_import_mask,
                         labels, current_t=None, prev_non_import_mask=None,p=0.5,**kwargs):

        bz=non_import_mask.shape[0]
        non_import_mask = torch.where(non_import_mask.sum(dim=0, keepdim=True) > int(bz*0.5), torch.tensor(True), torch.tensor(False)) # [1,dim]
        # print(non_import_mask.sum(dim=-1))

        random_mask = self.generate_random_array_torch(p=p,size=features.shape).to(self.configs['device']) # [1,dim]
        non_import_mask = non_import_mask & random_mask
        # print(non_import_mask.shape,non_import_mask.sum(dim=-1))

        # TODO:将之前任务不重要的特征mask与当前任务结合
        if prev_non_import_mask is not None:
            prev_non_import_mask = torch.all(prev_non_import_mask, dim=0, keepdim=True)
            non_import_mask = non_import_mask & prev_non_import_mask

        important_enhance_loss = 0.
        if not self.configs['not_use_more']:
            important_features = features * torch.where((~non_import_mask),-1.*torch.tensor(1.),-1.*torch.tensor(1.)).to(self.configs['device'])
            important_logits = model.get_logits(important_features)
            important_logit = []
            for idx, t in enumerate(tasks):  # idx是样本索引，t是任务索引
                important_logit.append(important_logits[t][idx])  # 768
            important_logit = torch.stack(important_logit, dim=0)  # bz, 768
            important_enhance_loss = self.cross(important_logit, labels)

        zero_base_loss = 0.
        non_important_unlearn_loss = 0.
        if not self.configs['not_use_less']:
            ##############################################################
            zero_base_logits = model.get_logits(torch.zeros_like(features))
            zero_base_logit = []
            for idx, t in enumerate(tasks):  # idx是样本索引，t是任务索引
                zero_base_logit.append(zero_base_logits[t][idx])  # 768
            zero_base_logit = torch.stack(zero_base_logit, dim=0)  # bz, 768
            zero_base_loss = self.cross(zero_base_logit,0.5*torch.ones_like(zero_base_logit))
            ##############################################################


            non_important_features = features * ((non_import_mask).float())
            non_important_logits = model.get_logits(non_important_features)
            non_important_logit = []
            for idx, t in enumerate(tasks):  # idx是样本索引，t是任务索引
                non_important_logit.append(non_important_logits[t][idx])  # 768
            non_important_logit = torch.stack(non_important_logit, dim=0)  # bz, 768
            non_important_unlearn_loss = self.cross(non_important_logit, 0.5 * torch.ones_like(non_important_logit))

        return important_enhance_loss+(non_important_unlearn_loss+zero_base_loss)/2

    def self_supvision(self,features,toxic_mask,non_toxic_mask):
        toxic_feas = features[toxic_mask]
        non_toxic_feas = features[non_toxic_mask]

        self_supervision_loss = 0.
        if len(toxic_feas) > 0:
            toxic_dist = compute_distance_matrix(toxic_feas, toxic_feas)  # bz,bz
            triu_mask = ~(torch.tril(torch.ones_like(toxic_dist)).bool())
            toxic_sup_loss = toxic_dist[triu_mask].mean()
            toxic_center_dist = compute_distance_matrix(toxic_feas,
                                                        toxic_feas.mean(dim=0, keepdim=True))  # bz,1
            toxic_center_loss = toxic_center_dist.mean()
            self_supervision_loss += (toxic_sup_loss + toxic_center_loss) / 2
        if len(non_toxic_feas) > 0:
            non_toxic_dist = compute_distance_matrix(non_toxic_feas, non_toxic_feas)  # bz,bz
            triu_mask = ~(torch.tril(torch.ones_like(non_toxic_dist)).bool())
            non_toxic_sup_loss = non_toxic_dist[triu_mask].mean()
            non_toxic_center_dist = compute_distance_matrix(non_toxic_feas,
                                                            non_toxic_feas.mean(dim=0,
                                                                                keepdim=True))  # bz,1
            non_toxic_center_loss = non_toxic_center_dist.mean()
            self_supervision_loss += (non_toxic_sup_loss + non_toxic_center_loss) / 2
        if len(toxic_feas) > 0 and len(non_toxic_feas) > 0:
            dis_matrix = compute_distance_matrix(toxic_feas, non_toxic_feas)
            loss_between_label = torch.clamp(dis_matrix.mean(dim=-1, keepdim=True) - dis_matrix,
                                             min=0.0).mean()
            self_supervision_loss += loss_between_label

        return self_supervision_loss


    def train_epoch(self, current_t, train_loader, pure_train_loader=None, use_unlearn=False, memoryloader=None):
        self.model.train()

        overall_non_import_mask = None
        for inputs, labels, tasks, _, batch_llm_input in tqdm(train_loader, desc='Training...'):
            batch_last_hidden_states, _ = self.model.get_features(inputs)

            ##############################################################################
            # 分类
            slm_cls_loss = 0.
            if self.configs['slm_cls']:
                slm_logits = self.model.get_logits(batch_last_hidden_states)
                slm_logit = []
                for idx, t in enumerate(tasks):  # idx是样本索引，t是任务索引
                    slm_logit.append(slm_logits[t][idx])  # 768
                slm_logit = torch.stack(slm_logit, dim=0)  # bz, 768
                slm_cls_loss = self.cross(slm_logit, labels)
            ##############################################################################
            # 特征按照预测toxic类别距离，对比，类内聚焦，类间拉远
            self_supervision_loss = 0.
            toxic_mask = (labels == 1)
            non_toxic_mask = (labels == 0)
            if self.configs['self_supervision']:
                self_supervision_loss += self.self_supvision(features=batch_last_hidden_states,
                                                             toxic_mask=toxic_mask,
                                                             non_toxic_mask=non_toxic_mask,)
            ##############################################################################

            cls_loss = 0.
            llm_cls_loss = 0.
            if self.configs['combine_method']!='no':
                llm_batch_last_hidden_states, _ = self.model.get_features(batch_llm_input)
                combined_features = self.combine_features(slm_features=batch_last_hidden_states,
                                                          llm_features=llm_batch_last_hidden_states,
                                                          method=self.configs['combine_method'],
                                                          model=self.model,
                                                          noised=True)
                ##############################################################################
                # 分类
                logits = self.model.get_logits(combined_features)
                logit = []
                for idx, t in enumerate(tasks):  # idx是样本索引，t是任务索引
                    logit.append(logits[t][idx])  # 768
                logit = torch.stack(logit, dim=0)  # bz, 768
                cls_loss = self.cross(logit, labels)
                ##############################################################################
                if self.configs['llm_cls']:
                    llm_logits = self.model.get_logits(llm_batch_last_hidden_states)
                    llm_logit = []
                    for idx, t in enumerate(tasks):  # idx是样本索引，t是任务索引
                        llm_logit.append(llm_logits[t][idx])  # 768
                    llm_logit = torch.stack(llm_logit, dim=0)  # bz, 768
                    llm_cls_loss = self.cross(llm_logit, labels)
                ##############################################################################
                if self.configs['self_supervision']:
                    ############################################
                    self_supervision_loss += self.self_supvision(features=combined_features,
                                                                 toxic_mask=toxic_mask,
                                                                 non_toxic_mask=non_toxic_mask, )
                    ############################################
                    self_supervision_loss += self.self_supvision(features=llm_batch_last_hidden_states,
                                                                 toxic_mask=toxic_mask,
                                                                 non_toxic_mask=non_toxic_mask, )
                    self_supervision_loss = self_supervision_loss / 3
                ############################################


            ###############################################################################
            # 对样本特征的非重要特征进行遮掩，对重要特征加强分类
            unlearn_loss = 0.
            if use_unlearn:
                shap_values = self.get_ig_abbr(
                    classifiers=self.model.classifiers,
                    features=batch_last_hidden_states.detach(),
                    tasks=tasks,
                    method=self.abbr_method
                )
                non_import_mask, import_mask = self.get_mask_for_importance(shap_values=shap_values) # [bz,dim]

                unlearn_loss = self.get_unlearn_shap(
                    model=self.model,
                    features=batch_last_hidden_states,
                    tasks=tasks,
                    labels=labels,
                    non_import_mask=non_import_mask,
                    current_t=current_t,
                    p=self.configs['mask_p']
                )
            ###############################################################################

            total_loss = (cls_loss + unlearn_loss * self.configs['unlearn_alpha'] +
                          slm_cls_loss * self.configs['slm_cls_alpha'] + llm_cls_loss * self.configs['llm_cls_alpha'] +
                          self_supervision_loss*self.configs['supervision_alpha'])


            if self.configs['replay_memory'] and memoryloader is not None:
                replay_loss = self.get_replay_loss(memoryloder=memoryloader)
                total_loss += replay_loss

                # Backward
            self.optimizer.zero_grad()
            self.classifier_optimizer.zero_grad()

            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.configs['clipgrad'])

            self.optimizer.step()
            self.classifier_optimizer.step()

        return None

    def get_memory(self, current_t, dataset, model=None, method='kmeans'):
        if model is None:
            model = deepcopy(self.model).eval()
        else:
            model = deepcopy(model).eval()

        if method == 'random':
            index = torch.randint(0, len(dataset), (self.memory_size,))

            memory_samples = []
            for idx in index:
                memory_samples.append(dataset[idx])

            return memory_samples

        elif method == 'kmeans':
            model.eval()
            hiddens = []
            correct_index = []
            with torch.no_grad():
                for idx, (inputs, labels, _, _, llm_inputs) in enumerate(dataset):
                    hidden, _ = model.get_features( {"text_inputs": utils.to_cuda(inputs, device=self.configs['device'])})

                    if self.configs['combine_method']!='no':
                        llm_hidden, _ = model.get_features( {"text_inputs": utils.to_cuda(llm_inputs, device=self.configs['device'])})
                        combined_hidden = self.combine_features(slm_features=hidden,
                                                                llm_features=llm_hidden,
                                                                method=self.configs['combine_method'],
                                                                model=model,
                                                                noised=False)
                        logits = model.classifiers[current_t](combined_hidden)  # # bz,num_class
                    else:
                        logits = model.classifiers[current_t](hidden)  # # bz,num_class

                    _, pred = logits.max(-1)

                    if pred == labels:
                        hiddens.append(hidden.cpu().numpy())
                        correct_index.append(idx)

            hiddens = np.concatenate(hiddens, axis=0)
            print("hidden尺寸：", hiddens.shape)

            kmeans = KMeans(n_clusters=self.memory_size, random_state=0, n_init=self.memory_size)
            # kmeans = KMeans(n_clusters=memory_size, random_state=0)
            distances = kmeans.fit_transform(hiddens)  # [total_num,memory_size]

            index = distances.argmin(axis=0)

            memory_samples = []
            for idx in index:
                idx = correct_index[idx]  # 将预测正确的样本索引转为数据集中的索引
                memory_samples.append(dataset[idx])

            return memory_samples


        elif method == 'kmeans_wise_label':
            model.eval()
            toxic_hiddens = []
            correct_toxic_index = []

            non_toxic_hiddens = []
            correct_non_toxic_index = []
            with torch.no_grad():
                for idx, (inputs, labels, _, _, llm_inputs) in enumerate(dataset):
                    hidden, _ = model.get_features( {"text_inputs": utils.to_cuda(inputs, device=self.configs['device'])})
                    if self.configs['combine_method'] != 'no':
                        llm_hidden, _ = model.get_features(
                            {"text_inputs": utils.to_cuda(llm_inputs, device=self.configs['device'])})
                        combined_hidden = self.combine_features(slm_features=hidden,
                                                                llm_features=llm_hidden,
                                                                method=self.configs['combine_method'],
                                                                model=model,
                                                                noised=False)
                        logits = model.classifiers[current_t](combined_hidden)  # # bz,num_class
                    else:
                        logits = model.classifiers[current_t](hidden)  # # bz,num_class

                    _, pred = logits.max(-1)

                    if pred == labels:
                        if labels==1:
                            toxic_hiddens.append(hidden.cpu().numpy())
                            correct_toxic_index.append(idx)
                        else:
                            non_toxic_hiddens.append(hidden.cpu().numpy())
                            correct_non_toxic_index.append(idx)

            toxic_hiddens = np.concatenate(toxic_hiddens, axis=0)
            print("toxic hidden尺寸：", toxic_hiddens.shape)

            non_toxic_hiddens = np.concatenate(non_toxic_hiddens, axis=0)
            print("non toxic hidden尺寸：", non_toxic_hiddens.shape)

            toxic_kmeans = KMeans(n_clusters=self.memory_size//2, random_state=0, n_init=self.memory_size)
            toxic_distances = toxic_kmeans.fit_transform(toxic_hiddens)  # [toxic_num,memory_size//2]
            toxic_index = toxic_distances.argmin(axis=0)
            toxic_samples = []
            for idx in toxic_index:
                idx = correct_toxic_index[idx]  # 将预测正确的样本索引转为数据集中的索引
                toxic_samples.append(dataset[idx])

            non_toxic_kmeans = KMeans(n_clusters=self.memory_size//2, random_state=0, n_init=self.memory_size)
            non_toxic_distances = non_toxic_kmeans.fit_transform(non_toxic_hiddens)  # [non_toxic_num,memory_size//2]
            non_toxic_index = non_toxic_distances.argmin(axis=0)
            non_toxic_samples = []
            for idx in non_toxic_index:
                idx = correct_non_toxic_index[idx]  # 将预测正确的样本索引转为数据集中的索引
                non_toxic_samples.append(dataset[idx])

            return toxic_samples+non_toxic_samples

    def eval(self, current_t, valid_loader, train=False):
        self.model.eval()

        total_loss = 0.
        total_num = 0
        preds, trues = [], []
        slm_preds = []
        with torch.no_grad():
            for inputs, labels, tasks, _, llm_input in tqdm(valid_loader, desc='Validing...'):
                batch_last_hidden_states, _ = self.model.get_features(inputs)
                llm_batch_last_hidden_states, _ = self.model.get_features(llm_input)
                combined_features = self.combine_features(slm_features=batch_last_hidden_states,
                                                          llm_features=llm_batch_last_hidden_states,
                                                          method=self.configs['combine_method'],
                                                          model=self.model,
                                                          noised=False)

                logits = self.model.get_logits(combined_features)
                logit = []
                for idx, t in enumerate(tasks):  # idx是样本索引，t是任务索引
                    logit.append(logits[t][idx])  # 768
                logit = torch.stack(logit, dim=0)  # bz, 768
                outputs = torch.stack(logits, dim=1)  # bz,class_head_num,label_num
                ps = outputs.max(dim=1)[0]
                _, pred = ps.max(1)
                preds.extend(pred.cpu().numpy().tolist())

                ##########################################################
                slm_logits = self.model.get_logits(batch_last_hidden_states)
                slm_outputs = torch.stack(slm_logits, dim=1)  # bz,class_head_num,label_num
                slm_ps = slm_outputs.max(dim=1)[0]
                _, slm_pred = slm_ps.max(1)
                slm_preds.extend(slm_pred.cpu().numpy().tolist())
                ##########################################################

                trues.extend(labels.cpu().numpy().tolist())

                eval_loss = self.cross(logit, labels)
                total_loss = total_loss + eval_loss.data.cpu().numpy() * labels.shape[0]
                total_num += labels.shape[0]

        valid_metrics = self.get_metrics(preds=preds, trues=trues)

        valid_metrics.update({"loss": total_loss / total_num})

        slm_valid_metrics = self.get_metrics(preds=slm_preds, trues=trues)

        valid_metrics.update({"slm_acc": slm_valid_metrics['acc']})
        valid_metrics.update({"slm_f1": slm_valid_metrics['f1']})
        valid_metrics.update({"slm_recall": slm_valid_metrics['recall']})

        return valid_metrics

    def test(self, current_t, test_loader, out_preds=False):
        self.model.eval()

        total_loss = 0.
        total_num = 0
        preds, trues = [], []
        slm_preds = []
        y_scores = []
        with torch.no_grad():
            for inputs, labels, tasks, _, llm_input in tqdm(test_loader, desc='Testing...'):
                batch_last_hidden_states, _ = self.model.get_features(inputs)
                llm_batch_last_hidden_states, _ = self.model.get_features(llm_input)
                combined_features = self.combine_features(slm_features=batch_last_hidden_states,
                                                          llm_features=llm_batch_last_hidden_states,
                                                          method=self.configs['combine_method'],
                                                          model=self.model,
                                                          noised=False)


                logits = self.model.get_logits(combined_features)

                logit = []
                for idx, t in enumerate(tasks):  # idx是样本索引，t是任务索引
                    logit.append(logits[t][idx])  # 768
                logit = torch.stack(logit, dim=0)  # bz, 768

                test_loss = self.cross(logit, labels)

                outputs = torch.stack(logits, dim=1)  # bz,class_head_num,label_num
                ps = outputs.max(dim=1)[0]
                _, pred = ps.max(1)

                scores = torch.stack(logits, dim=1).softmax(dim=-1).max(dim=1)[0][:,1]
                y_scores.extend(scores.cpu().numpy().tolist())

                trues.extend(labels.cpu().numpy().tolist())
                preds.extend(pred.cpu().numpy().tolist())

                ##########################################################
                slm_logits = self.model.get_logits(batch_last_hidden_states)
                slm_outputs = torch.stack(slm_logits, dim=1)  # bz,class_head_num,label_num
                slm_ps = slm_outputs.max(dim=1)[0]
                _, slm_pred = slm_ps.max(1)
                slm_preds.extend(slm_pred.cpu().numpy().tolist())
                ##########################################################

                total_loss += test_loss.data.cpu().numpy() * labels.shape[0]
                total_num += labels.shape[0]

        # 3. 调用sklearn计算AUC和ROC曲线
        sklearn_auc = roc_auc_score(trues, y_scores)
        fpr, tpr, thresholds = roc_curve(trues, y_scores)

        test_metrics = self.get_metrics(preds=preds, trues=trues)
        test_metrics.update({"loss": total_loss / total_num})

        test_metrics.update({"auc":sklearn_auc})

        slm_test_metrics = self.get_metrics(preds=slm_preds, trues=trues)
        test_metrics.update({"slm_acc": slm_test_metrics['acc']})
        test_metrics.update({"slm_f1": slm_test_metrics['f1']})
        test_metrics.update({"slm_recall": slm_test_metrics['recall']})

        if out_preds:
            return test_metrics,trues,[slm_preds,preds]
        else:
            return test_metrics


    def slm_test(self, current_t, test_loader, out_preds=False):
        self.model.eval()

        total_num = 0
        preds, trues = [], []
        slm_preds = []
        with torch.no_grad():
            for inputs, labels, tasks, _, llm_input in tqdm(test_loader, desc='Testing...'):
                batch_last_hidden_states, _ = self.model.get_features(inputs)

                slm_logits = self.model.get_logits(batch_last_hidden_states)
                slm_outputs = torch.stack(slm_logits, dim=1)  # bz,class_head_num,label_num
                slm_ps = slm_outputs.max(dim=1)[0]
                _, slm_pred = slm_ps.max(1)
                slm_preds.extend(slm_pred.cpu().numpy().tolist())

                total_num += labels.shape[0]

        test_metrics = self.get_metrics(preds=slm_preds, trues=trues)

        slm_test_metrics = self.get_metrics(preds=slm_preds, trues=trues)
        test_metrics.update({"slm_acc": slm_test_metrics['acc']})
        test_metrics.update({"slm_f1": slm_test_metrics['f1']})
        test_metrics.update({"slm_recall": slm_test_metrics['recall']})

        if out_preds:
            return test_metrics,trues,[slm_preds,preds]
        else:
            return test_metrics



    def get_overlap_shap_loss(self, hiddens, prev_hiddens,non_import_mask):
        if non_import_mask.shape[0] == 1:
            non_import_mask = non_import_mask.repeat(hiddens[0].shape[0], 1)

        total_important_loss = 0.
        for ti, (hidden, prev_hidden) in enumerate(zip(hiddens, prev_hiddens)):
            hidden = hidden * ((~non_import_mask).float()) # True->False->0

            prev_hidden = prev_hidden * ((~non_import_mask).float())

            important_sims = compute_cos_sim(hidden, prev_hidden)
            important_sims = F.softmax(important_sims, dim=-1)  # [memory_size,memory_size]
            diag_sims = torch.diag(important_sims)
            importance_loss = -torch.log(diag_sims)
            total_important_loss = total_important_loss + importance_loss.mean()

        return total_important_loss


def compute_cos_sim(tensor_a, tensor_b):
    """
    tensor_a [k, m]
    tensor_b [n, m]
    """
    norm_a = torch.norm(tensor_a, dim=1).unsqueeze(1)  # [k, 1]
    norm_b = torch.norm(tensor_b, dim=1).unsqueeze(0)  # [1, n]
    cos_sim = torch.mm(tensor_a, tensor_b.T) / torch.mm(norm_a, norm_b)  # [k, n]
    return cos_sim




def compute_distance_matrix(A, B):
    """
    :param A: [m,d]
    :param B: [n,d
    :return: [m,n]
    """
    distance_matrix = torch.cdist(A,B)
    return distance_matrix



def gaussian_kernel(size, sigma=1):
    """生成二维高斯核"""
    x, y = np.mgrid[-size//2 + 1:size//2 + 1, -size//2 + 1:size//2 + 1]
    g = np.exp(-((x**2 + y**2) / (2.0 * sigma**2)))
    return g / g.sum()  # 归一化确保总和为1



def element_wise_similarity(A, B, method='linear', window_size=3):
    """
    逐元素计算相似度并归一化到 [0,1]

    参数:
    - method: 'linear'（线性缩放）或 'gaussian'（高斯核）或 局部上下文（conv）
    """
    # 计算原始差异（可根据需求调整为其他度量）
    diff = np.abs(A - B)

    if method == 'linear':
        # 线性缩放：max_diff 对应 0，0 对应 1
        max_diff = np.max(diff)
        if max_diff == 0:
            return np.ones_like(diff)
        return 1 - np.divide(diff, max_diff)

    elif method == 'gaussian':
        # 高斯核：相似度随差异增大而指数衰减
        sigma = np.std(diff)  # 自动设置sigma为差异的标准差
        return np.exp(np.divide(-diff ** 2, (2 * sigma ** 2 + 1e-12)))

    elif method == 'conv':
        """
        基于局部窗口计算相似度

        参数:
        - window_size: 滑动窗口大小（奇数）
        """
        # 确保窗口大小为奇数
        if window_size % 2 == 0:
            window_size += 1

        # 计算局部差异（使用均方误差）
        diff = (A - B) ** 2

        # 使用卷积计算局部平均差异
        if diff.ndim==2:
            # kernel = np.ones((window_size, window_size)) / (window_size ** 2)
            kernel = gaussian_kernel(window_size, sigma=1)
            local_diff = convolve2d(diff, kernel, mode='same', boundary='fill')
        elif diff.ndim==1:
            # kernel = np.ones(window_size) / (window_size ** 2)
            kernel = gaussian_kernel(window_size, sigma=1).sum(axis=-1)
            local_diff = convolve(diff, kernel, mode='same')

        # 归一化到 [0,1]
        max_diff = np.max(local_diff)
        if max_diff == 0:
            return np.ones_like(local_diff)
        return 1 - np.divide(local_diff, max_diff)


    elif method == 'conv_gaussian':
        """
        基于局部窗口计算相似度

        参数:
        - window_size: 滑动窗口大小（奇数）
        """
        # 确保窗口大小为奇数
        if window_size % 2 == 0:
            window_size += 1

        # 计算局部差异（使用均方误差）
        diff = (A - B) ** 2

        # 使用卷积计算局部平均差异
        if diff.ndim == 2:
            # kernel = np.ones((window_size, window_size)) / (window_size ** 2)
            kernel = gaussian_kernel(window_size, sigma=1)
            local_diff = convolve2d(diff, kernel, mode='same', boundary='fill')
        elif diff.ndim == 1:
            # kernel = np.ones(window_size) / (window_size ** 2)
            kernel = gaussian_kernel(window_size, sigma=1).sum(axis=-1)
            local_diff = convolve(diff, kernel, mode='same')

        # 归一化到 [0,1]
        sigma = np.std(local_diff)  # 自动设置sigma为差异的标准差
        return np.exp(np.divide(-local_diff ** 2, (2 * sigma ** 2 + 1e-12)))

    elif method == 'cos':
        # 确保 A 和 B 的维度相同
        assert A.shape == B.shape, "Input matrices must have the same shape"

        # 计算每个元素的点积、模长
        dot_product = A * B
        norm_A = np.sqrt(A ** 2)
        norm_B = np.sqrt(B ** 2)

        # 计算余弦相似度 [-1,1]
        cos_sim = np.divide(dot_product, (norm_A * norm_B + 1e-12))

        # 缩放到 [0,1]
        return (cos_sim + 1) / 2

    else:
        raise ValueError("Unsupported method")


