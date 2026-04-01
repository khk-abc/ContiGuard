import os
import sys

current_file_path = os.path.abspath(__file__)
current_directory = os.path.dirname(current_file_path)
sys.path.append(os.path.dirname(current_directory))

from models.encoders import NaiveTextEncoder
from models.classifiers import MLPClassifier
import torch.nn as nn
from all_utils.shap_computing import get_shap_values, visual_shap
import torch


class Net(nn.Module):
    def __init__(self, configs, taskcla, **kwargs):
        super(Net, self).__init__()

        self.name='naive'

        self.taskcla = taskcla

        self.configs = configs
        self.text_encoder = NaiveTextEncoder(configs=configs)

        self.classifiers = torch.nn.ModuleList()
        for t, n in self.taskcla:
            self.classifiers.append(MLPClassifier(configs=configs, num_class=n))

    def get_features(self,inputs, out_full_last_states=False):
        if out_full_last_states:
            encoded_feas, hidden_states, full_last_states = self.text_encoder(inputs=inputs,
                                                                              out_full_last_states=out_full_last_states)
            return encoded_feas, hidden_states, full_last_states
        else:
            encoded_feas,hidden_states = self.text_encoder(inputs=inputs)
            return encoded_feas,hidden_states

    def get_logits(self,features):
        logits = []
        for t, n in self.taskcla:
            logits.append(self.classifiers[t](encoded_feas=features))

        return logits

    def forward(self, inputs):
        # hidden_states: tuple, len=13, 第0个是嵌入层embedding层的输出
        encoded_feas,hidden_states = self.text_encoder(inputs=inputs)

        logits = []
        for t, n in self.taskcla:
            logits.append(self.classifiers[t](encoded_feas=encoded_feas))

        return logits


if __name__ == "__main__":
    import torch

    configs = {
        'bert_path': "/home/kanghankun/project/pretrained_models/bert-base-uncased",
        'fea_dim': 768,
        "drop_p": 0.5
    }

    inputs = {
        "text_inputs": {
            "input_ids": torch.randint(1, 100, (32, 200)),
            "attention_mask": torch.randint(0, 2, (32, 200)),
            "token_type_ids": torch.randint(0, 2, (32, 200)),
        }
    }

    model = Net(configs=configs, taskcla=[(0, 2), (1, 3)])
    logit = model(inputs)
    print(len(logit))

    for lo in logit:
        print(lo.shape)
