import os
import sys
current_file_path = os.path.abspath(__file__)
current_directory = os.path.dirname(os.path.dirname(current_file_path))
sys.path.append(current_directory)

import seaborn as sns
import matplotlib.pyplot as plt
import shap
import numpy as np


def get_shap_values(model,datas):
    # explainer = shap.DeepExplainer(model, datas)
    explainer = shap.GradientExplainer(model, datas)
    shap_values = explainer.shap_values(datas)

    return shap_values


def visual_shap(shap_values,save_path=None):
    # 使用 seaborn 画热力图
    plt.figure(figsize=(8, 6))
    sns.heatmap(shap_values, cmap="YlGnBu")
    # sns.heatmap(shap_values, cmap="coolwarm")

    if save_path is not None:
        plt.savefig(save_path)



if __name__=="__main__":

    import torch
    import torch.nn as nn



    class debug(nn.Module):
        def __init__(self):
            super(debug,self).__init__()
            self.ffn=nn.Linear(768,2)

        def forward(self,x):
            bz=x.shape[0]//2
            x0 = x[:bz]
            return self.ffn(x0)


    model = debug()

    # can not
    # explainer = shap.GradientExplainer(lambda x:model(x,torch.randn(32,768)),torch.randn(32,768))
    # shap_values = explainer.shap_values(torch.randn(32,768))

    explainer = shap.GradientExplainer(model, torch.randn(32, 768))
    shap_values = explainer.shap_values(torch.randn(32, 768))


    print(shap_values)
    print(len(shap_values))
    print(shap_values[0].shape,shap_values[1].shape)

