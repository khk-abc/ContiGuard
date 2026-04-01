from transformers import BertModel, RobertaModel, AutoModel
import torch
import torch.nn as nn
import torch.nn.functional as F


class NaiveTextEncoder(nn.Module):
    def __init__(self, configs):
        super(NaiveTextEncoder, self).__init__()

        self.configs = configs
        self.text_encoder = AutoModel.from_pretrained(self.configs['bert_path'])

        self.ffn = nn.Sequential(
            nn.Linear(in_features=self.configs['fea_dim'],
                      out_features=self.configs['fea_dim']),
            nn.Tanh(),
            nn.Dropout(p=self.configs['drop_p']),
        )

    def forward(self, inputs, out_full_last_states=False):
        text_inputs = inputs['text_inputs']

        feas = self.text_encoder(**text_inputs,output_hidden_states=True)

        last_hidden_states = feas['last_hidden_state'].mean(dim=1)
        # last_hidden_states = ((feas['last_hidden_state'] * text_inputs["attention_mask"].unsqueeze(dim=-1)).sum(dim=1) / text_inputs["attention_mask"].sum(dim=1, keepdim=True))

        encoded_feas = self.ffn(last_hidden_states)
        # encoded_feas = last_hidden_states

        if out_full_last_states:
            return encoded_feas, feas.hidden_states, feas['last_hidden_state']
        else:
            return encoded_feas, feas.hidden_states


class Expert(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Expert, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.tanh(self.fc1(x))
        return self.fc2(x)


class MoETextEncoder(nn.Module):
    def __init__(self, configs,
                 # num_experts=10,
                 input_dim=768,
                 hidden_dim=1024,
                 output_dim=768
                 ):
        super(MoETextEncoder, self).__init__()

        num_experts = configs['num_experts']

        self.configs = configs
        self.text_encoder = AutoModel.from_pretrained(self.configs['bert_path'])

        self.experts = nn.ModuleList([Expert(input_dim, hidden_dim, output_dim) for _ in range(num_experts)])

    def forward(self, inputs):
        text_inputs = inputs['text_inputs']

        feas = self.text_encoder(**text_inputs)

        pooler = feas['pooler_output']

        last_hidden_states = feas['last_hidden_state'].mean(dim=1)

        expert_outputs = [expert(last_hidden_states) for expert in self.experts]
        expert_outputs = torch.stack(expert_outputs, dim=-1)  # bz,dim,num_experts

        return last_hidden_states, expert_outputs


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

    model = NaiveTextEncoder(configs=configs)
    out = model(inputs=inputs)
    print(out.shape)

    model = MoETextEncoder(configs=configs, num_experts=10)
    out, experts = model(inputs=inputs)
    print(out.shape)
    print(experts.shape)
