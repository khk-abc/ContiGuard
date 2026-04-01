import torch
import torch.nn as nn
from transformers import AutoModel

class MLPClassifier(nn.Module):
    def __init__(self,configs,num_class):
        super(MLPClassifier, self).__init__()

        self.configs = configs

        self.lastout = nn.Linear(configs['fea_dim'],num_class)

    def forward(self,encoded_feas):
        logits = self.lastout(encoded_feas)

        return logits

class NaiveTextEncoder(nn.Module):
    def __init__(self, configs):
        super(NaiveTextEncoder, self).__init__()

        self.configs = configs
        self.text_encoder = AutoModel.from_pretrained(self.configs['bert_path'])

        self.ffn = nn.Sequential(
            nn.Linear(in_features=self.configs['fea_dim'],
                      out_features=self.configs['fea_dim']),
            nn.Tanh(),
            nn.Dropout(p=self.configs['drop_p'])
        )

    def forward(self, inputs_embeds, attention_mask,token_type_ids):

        feas = self.text_encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        last_hidden_states = feas['last_hidden_state'].mean(dim=1)

        encoded_feas = self.ffn(last_hidden_states)

        return encoded_feas


class DetectorForAnalyzer(nn.Module):
    def __init__(self, configs, taskcla):
        super(DetectorForAnalyzer, self).__init__()

        self.name='naive'
        self.taskcla = taskcla

        self.configs = configs
        self.text_encoder = NaiveTextEncoder(configs=configs)

        self.classifiers = torch.nn.ModuleList()
        for t, n in self.taskcla:
            self.classifiers.append(MLPClassifier(configs=configs, num_class=n))


    def get_features(self,inputs_embeds, attention_mask,token_type_ids):
        encoded_feas = self.text_encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        return encoded_feas

    def get_logits(self,features):
        logits = []
        for t, n in self.taskcla:
            logits.append(self.classifiers[t](encoded_feas=features))

        return logits


    def forward(self, inputs_embeds, attention_mask,token_type_ids):
        encoded_feas = self.text_encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        logits = []
        for t, n in self.taskcla:
            logits.append(self.classifiers[t](encoded_feas=encoded_feas))

        return logits


    def analyze_forward(self,inputs_embeds, time, attention_mask,token_type_ids):
        encoded_features = self.get_features(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        logits = self.get_logits(
            features=encoded_features
        )

        return logits[time]