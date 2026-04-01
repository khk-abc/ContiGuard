from matplotlib import pyplot as plt
import seaborn as sns
import torch
import os
from scipy.stats import gaussian_kde
import numpy as np


pert_version = 'patter_wise_pert_datasets_v1'
data_versioin = 'debug_balanced_split_v1'
encoder = 'bert-base-uncased'
order = 'insert_repeat_swap_remove_homoglyph_maskword_abbr_authorize_distractor'
exp = "mlp"

model_path = f'../ckpts/{pert_version}/{data_versioin}/{exp}/{order}/{encoder}'
sources = [task+"-"+str(idx) for idx,task in enumerate(order.split('_'))]


states = {}
for sour in sources:
    state = torch.load(os.path.join(model_path, f'mlp_ours_0_{sour}_best.pth'), map_location='cpu')
    states[sour] = state


layers=12
for layer_index in range(layers):
    fig, axes = plt.subplots(len(states), 2)
    for idx, (sour, state) in enumerate(states.items()):
        print(state.keys())
        key1=f'text_encoder.text_encoder.encoder.layer.{layer_index}.intermediate.dense.weight'
        key2=f'text_encoder.text_encoder.encoder.layer.{layer_index}.output.dense.weight'
        print(state[key1].shape)
        print(state[key2].shape)
        state[key1] = state[key1].numpy()
        state[key2] = state[key2].numpy()

        # sns.heatmap(state[key1],cmap='viridis',vmin=-0.1,vmax=0.1,ax=axes[idx,0])

        axes[idx,0].hist(state[key1].flatten(), bins=50)

        # kde = gaussian_kde(state[key1].flatten())
        # x = np.linspace(np.min(state[key1]), np.max(state[key1]), 1000)
        # y = kde(x)
        # axes[idx,0].plot(x,y)

        axes[idx,0].set_title(f'{sour} layer {layer_index} intermediate')

        # sns.heatmap(state[key2], cmap='viridis',vmin=-0.1,vmax=0.1,ax=axes[idx,1])



        axes[idx,1].hist(state[key2].flatten(), bins=50)

        # kde = gaussian_kde(state[key2].flatten())
        # x = np.linspace(np.min(state[key2]), np.max(state[key2]), 1000)
        # y = kde(x)
        # axes[idx,1].plot(x, y)

        axes[idx,1].set_title(f'{sour} layer {layer_index} output')

    plt.tight_layout()
    plt.show()