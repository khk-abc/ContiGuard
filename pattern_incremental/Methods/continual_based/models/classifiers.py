
import torch
import torch.nn as nn

class MLPClassifier(nn.Module):
    def __init__(self,configs,num_class):
        super(MLPClassifier, self).__init__()

        self.configs = configs

        self.lastout = nn.Linear(configs['fea_dim'],num_class)

    def forward(self,encoded_feas):
        logits = self.lastout(encoded_feas)

        return logits


import torch.nn.functional as F
class MoEClassifier(nn.Module):
    def __init__(self,configs,num_class,input_dim=768, num_experts=10):
        super(MoEClassifier, self).__init__()

        self.configs = configs

        self.gate = nn.Linear(input_dim, num_experts)

        self.lastout = nn.Linear(configs['fea_dim'],num_class)

    def forward(self,last_hidden_states, expert_outputs):
        gate_output = F.softmax(self.gate(last_hidden_states), dim=-1)  # bz,num_experts
        encoded_feas = torch.sum(gate_output.unsqueeze(dim=1) * expert_outputs, dim=-1)

        logits = self.lastout(encoded_feas)

        return logits



# class MoEClassifier_v1(nn.Module):
#     def __init__(self,configs,num_class,input_dim=768, num_experts=10):
#         super(MoEClassifier_v1, self).__init__()
#
#         self.configs = configs
#
#         self.gate = nn.Linear(num_experts,1,bias=False)
#
#         self.lastout = nn.Linear(configs['fea_dim'],num_class)
#
#     def forward(self,expert_outputs,last_hidden_states):
#         # print(self.gate.weight.data.shape)  # [1,num_experts]
#         self.gate.weight.data = F.softmax(self.gate.weight.data,dim=-1) # 这种情况下相当于使用全连接来学习对应专家的权重值，这个权重值一旦训练结束便静态
#         encoded_feas = self.gate(expert_outputs).squeeze(dim=-1) # bz,dim,num_experts -> bz,dim,1 -> bz,dim
#
#         logits = self.lastout(encoded_feas+last_hidden_states)
#
#         return logits


# class MoEClassifier_v1(nn.Module):
#     def __init__(self,configs,num_class,input_dim=768, num_experts=10):
#         super(MoEClassifier_v1, self).__init__()
#
#         self.configs = configs
#
#         self.gate = nn.Linear(input_dim, num_experts)
#
#         self.lastout = nn.Linear(configs['fea_dim'],num_class)
#
#     def forward(self,expert_outputs,last_hidden_states):
#
#         gate_output = F.softmax(self.gate(last_hidden_states), dim=-1)  # bz,num_experts， 这种情况权重门控值会根据输入变化
#         encoded_feas = torch.sum(gate_output.unsqueeze(dim=1) * expert_outputs, dim=-1) # bz,dim
#
#         logits = self.lastout(encoded_feas+last_hidden_states)
#
#         return logits

class MoEClassifier_v1(nn.Module):
    def __init__(self, configs, num_class, input_dim=768,
                 # num_experts=10
                 ):
        super(MoEClassifier_v1, self).__init__()

        self.configs = configs

        num_experts = self.configs['num_experts']

        self.gate = nn.Linear(input_dim, num_experts)

        self.lastout = nn.Linear(configs['fea_dim'], num_class)

    def forward(self, all_out_puts):
        # bz,dim, num_experts, 2
        expert_outputs = all_out_puts[:,:,:,0] # # bz,dim, num_experts,
        last_hidden_states = all_out_puts[:,:,:,1][:,:,0] # bz,dim, num_experts,->bz,dim

        gate_output = F.softmax(self.gate(last_hidden_states), dim=-1)  # bz,num_experts， 这种情况权重门控值会根据输入变化
        encoded_feas = torch.sum(gate_output.unsqueeze(dim=1) * expert_outputs, dim=-1)  # bz,dim

        logits = self.lastout(encoded_feas + last_hidden_states)

        return logits


if __name__=="__main__":
    import torch

    configs = {
        'bert_path':"/home/kanghankun/project/pretrained_models/bert-base-uncased",
        'fea_dim':768,
        "drop_p":0.5
    }

    model = MLPClassifier(configs=configs,num_class=2)
    logit = model(encoded_feas=torch.randn(32,768))
    print(logit.shape)

    model = MoEClassifier(configs=configs, num_class=2)
    logit = model(last_hidden_states=torch.randn(32, 768),expert_outputs=torch.randn(32, 768, 10))
    print(logit.shape)

    model = MoEClassifier_v1(configs=configs, num_class=2)
    logit = model(expert_outputs=torch.randn(32, 768, 10))
    print(logit.shape)


