import os
import sys

current_file_path = os.path.abspath(__file__)
current_directory = os.path.dirname(current_file_path)
sys.path.append(os.path.dirname(current_directory))

from models.encoders import MoETextEncoder
from models.classifiers import MoEClassifier_v1
import torch.nn as nn
from all_utils.shap_computing import get_shap_values, visual_shap
import torch


class Net(nn.Module):
    def __init__(self, configs, taskcla, **kwargs):
        super(Net, self).__init__()
        self.name = 'moev1'

        self.taskcla = taskcla

        self.configs = configs
        self.text_encoder = MoETextEncoder(configs=configs)

        self.classifiers = torch.nn.ModuleList()
        for t, n in self.taskcla:
            self.classifiers.append(MoEClassifier_v1(configs=configs, num_class=n))

    def get_features(self, inputs):
        last_hidden_states, expert_outputs = self.text_encoder(inputs=inputs)

        return last_hidden_states, expert_outputs

    def get_logits(self, last_hidden_states, expert_outputs):
        logits = []
        for t, n in self.taskcla:
            # logits.append(self.classifiers[t](expert_outputs=expert_outputs,last_hidden_states=last_hidden_states))
            all_out_puts = torch.stack([expert_outputs,
                                        last_hidden_states.unsqueeze(dim=-1).repeat(1, 1, expert_outputs.shape[-1])],
                                       dim=-1)  # bz,dim,num_experts,2
            logits.append(self.classifiers[t](all_out_puts=all_out_puts))
        return logits

    def forward(self, inputs):

        last_hidden_states, expert_outputs = self.text_encoder(inputs=inputs)

        logits = []
        for t, n in self.taskcla:
            # logits.append(self.classifiers[t](expert_outputs=expert_outputs,last_hidden_states=last_hidden_states))
            all_out_puts = torch.stack([expert_outputs,
                                        last_hidden_states.unsqueeze(dim=-1).repeat(1, 1, expert_outputs.shape[-1])],
                                       dim=-1)  # bz,dim,num_experts,2
            logits.append(self.classifiers[t](all_out_puts=all_out_puts))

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
