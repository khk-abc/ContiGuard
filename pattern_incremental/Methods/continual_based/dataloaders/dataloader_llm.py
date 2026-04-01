import json
import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm
import numpy as np
import jsonlines


class ForCleanDataset(Dataset):
    def __init__(self, all_data_root_path, data_version,pert_name,tasks,
                 configs,):
        super(ForCleanDataset, self).__init__()

        self.all_data_root_path = all_data_root_path
        self.data_version = data_version
        self.pert_name = pert_name
        self.datas = self.read_datas()
        self.tasks = tasks
        self.configs = configs
        self.tokenizer = AutoTokenizer.from_pretrained(configs.get("bert_path"))

    def read_json(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            datas = json.load(f)
        return datas

    def read_jsonlines_data(self, file_path):
        datas = []
        with jsonlines.open(file_path, mode='r') as reader:
            for case in reader:
                datas.append(case)
        return datas

    def read_datas(self):
        test_file = os.path.join(self.all_data_root_path, self.pert_name, self.data_version, 'test.json')
        test_datas = self.read_json(test_file)

        return test_datas


    def processing(self, raw_sample):
        content = raw_sample["comment_text"]

        inputs = self.tokenizer(
            text=content,
            max_length=self.configs.get("max_length"),
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        label = torch.tensor(raw_sample["toxic"])

        return inputs, label

    def __getitem__(self, index):
        raw_item = self.datas[index]

        inputs, labels = self.processing(raw_sample=raw_item)

        task = self.tasks[index]

        return inputs, labels, task

    def __len__(self):
        return len(self.datas)


def collate_fn_for_clean(batch, device):
    text_inputs = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    tasks = [item[2] for item in batch]

    batch_text_inputs = dict.fromkeys(text_inputs[0].keys())
    for key in batch_text_inputs:
        batch_text_inputs[key] = torch.cat([item_input[key].cpu() for item_input in text_inputs], dim=0).to(device)

    batch_inputs = {}
    batch_inputs['text_inputs'] = batch_text_inputs

    batch_labels = torch.stack(labels, dim=0).to(device)

    return batch_inputs, batch_labels, tasks, None, None


class ForsaveDataset(Dataset):
    def __init__(self, datas, configs, llm_features=None, llm_text=None):
        super(ForsaveDataset, self).__init__()

        self.datas = datas
        self.configs = configs
        self.tokenizer = AutoTokenizer.from_pretrained(configs.get("bert_path"))

        self.llm_features = llm_features
        self.llm_text = llm_text

    def processing(self, raw_sample):
        content = raw_sample["pert_comment_text"]

        inputs = self.tokenizer(
            text=content,
            max_length=self.configs.get("max_length"),
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        label = torch.tensor(raw_sample["toxic"])

        return inputs, label

    @classmethod
    def processing_llm_text(self,llm_text):
        llm_text = llm_text.replace('the content is toxic.','')
        llm_text = llm_text.replace('the content is toxic','')
        llm_text = llm_text.replace('the content is non-toxic.','')
        llm_text = llm_text.replace('the content is non-toxic','')
        llm_text = llm_text.replace('THE CONTENT IS TOXIC.','')
        llm_text = llm_text.replace('THE CONTENT IS TOXIC','')
        llm_text = llm_text.replace('THE CONTENT IS NON-TOXIC.','')
        llm_text = llm_text.replace('THE CONTENT IS NON-TOXIC','')


        return llm_text

    def __getitem__(self, index):
        raw_item = self.datas[index]

        inputs, labels = self.processing(raw_sample=raw_item)

        item_id = raw_item['id']

        if self.llm_features is not None:
            llm_feature = self.llm_features[item_id]
        else:
            llm_feature = None

        if self.llm_text is not None:
            llm_input = self.llm_text[item_id]

            llm_input = self.processing_llm_text(llm_text=llm_input)

            llm_input = self.tokenizer(
                text=llm_input,
                max_length=self.configs.get("llm_max_length"),
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
        else:
            llm_input = None

        return inputs, labels, llm_feature, llm_input

    def __len__(self):
        return len(self.datas)


class ForrunDataset(Dataset):
    def __init__(self, xdatas, ydatas, tasks, llm_features=None, llm_input=None):
        super(ForrunDataset, self).__init__()
        self.xdatas = xdatas
        self.ydatas = ydatas
        self.tasks = tasks

        # self.llm_features = llm_features
        self.llm_features = [None,]*len(xdatas)  # 若直接使用llm文本，则不导入特征，防止占用显存
        self.llm_input = llm_input

        try:
            assert len(xdatas) == len(ydatas)
        except:
            raise ValueError("输入数据和标签数据不匹配！")

    def __getitem__(self, index):
        inputs = self.xdatas[index]
        labels = self.ydatas[index]
        task = self.tasks[index]
        if self.llm_features is not None:
            llm_feature = self.llm_features[index]
        else:
            llm_feature = None

        if self.llm_input is not None:
            llm_input = self.llm_input[index]
        else:
            llm_input = None

        return inputs, labels, task, llm_feature, llm_input

    def __len__(self):
        return len(self.xdatas)


def collate_fn(batch, device):
    text_inputs = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    tasks = [item[2] for item in batch]
    llm_features = [item[3] for item in batch]
    llm_input = [item[4] for item in batch]

    batch_text_inputs = dict.fromkeys(text_inputs[0].keys())
    for key in batch_text_inputs:
        batch_text_inputs[key] = torch.cat([item_input[key].cpu() for item_input in text_inputs], dim=0).to(device)

    batch_inputs = {}
    batch_inputs['text_inputs'] = batch_text_inputs

    batch_labels = torch.stack(labels, dim=0).to(device)

    if llm_features[0] is not None:
        batch_llm_features = torch.cat(llm_features, dim=0).to(device)  # bz, len, dim
    else:
        batch_llm_features = [None,]*batch_labels.shape[0]

    if llm_input[0] is not None:
        batch_llm_texts = dict.fromkeys(llm_input[0].keys())
        for key in batch_llm_texts:
            batch_llm_texts[key] = torch.cat([item_input[key].cpu() for item_input in llm_input], dim=0).to(device)

        batch_llm_input = {}
        batch_llm_input['text_inputs'] = batch_llm_texts # TODO: DEBUG: batch_text_inputs->batch_llm_texts AT 2024.12.03:20:18
    else:
        batch_llm_input = None

    return batch_inputs, batch_labels, tasks, batch_llm_features, batch_llm_input


class DataFetcher:
    def __init__(self, all_data_root_path,
                 data_version,
                 llm_feature_root_path=None,
                 prompt_version=None,
                 encoder_type=None,
                 llm_type=None,
                 **kwargs
                 ):
        self.all_data_root_path = all_data_root_path
        self.data_version = data_version

        # for llm features
        self.llm_feature_root_path = llm_feature_root_path
        self.prompt_version = prompt_version
        self.encoder_type = encoder_type
        self.llm_type = llm_type

        self.order = kwargs.get('order', None)

    def read_json(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            datas = json.load(f)
        return datas

    def read_jsonlines_data(self, file_path):
        datas = []
        with jsonlines.open(file_path, mode='r') as reader:
            for case in reader:
                datas.append(case)
        return datas

    def read_datas(self):
        pert_names = os.listdir(self.all_data_root_path)

        dataset_wise_pert = {}
        llm_features_wise_pert = {}
        llm_text_wise_pert = {}
        for pert_n in tqdm(pert_names, desc="reading datas ..."):
            train_file = os.path.join(self.all_data_root_path, pert_n, self.data_version, 'train.json')
            valid_file = os.path.join(self.all_data_root_path, pert_n, self.data_version, 'valid.json')
            test_file = os.path.join(self.all_data_root_path, pert_n, self.data_version, 'test.json')

            train_datas = self.read_json(train_file)
            valid_datas = self.read_json(valid_file)
            test_datas = self.read_json(test_file)

            train_llm_file = os.path.join(self.llm_feature_root_path, self.data_version, self.prompt_version, pert_n,
                                        f'train_{self.llm_type}.jsonl')
            test_llm_file = os.path.join(self.llm_feature_root_path, self.data_version, self.prompt_version, pert_n,
                                            f'test_{self.llm_type}.jsonl')
            valid_llm_file = os.path.join(self.llm_feature_root_path, self.data_version, self.prompt_version, pert_n,
                                            f'valid_{self.llm_type}.jsonl')

            train_llm_text = self.read_jsonlines_data(file_path=train_llm_file)
            print("warning: 获取llm文本：", train_llm_file)
            train_llm_text = {item['id']: item['response'][0].strip().replace('\n','') for item in train_llm_text}

            test_llm_text = None
            if os.path.exists(test_llm_file):
                test_llm_text = self.read_jsonlines_data(file_path=test_llm_file)
                test_llm_text = {item['id']: item['response'][0].strip().replace('\n','') for item in test_llm_text}

            valid_llm_text = None
            if os.path.exists(valid_llm_file):
                valid_llm_text = self.read_jsonlines_data(file_path=valid_llm_file)
                valid_llm_text = {item['id']: item['response'][0].strip().replace('\n', '') for item in valid_llm_text}


            dataset_wise_pert[pert_n] = {
                'train': train_datas,
                "valid": valid_datas,
                "test": test_datas
            }

            llm_features_wise_pert[pert_n] = {
                # "train": train_llm_features,
                "train": None,
                "test": None,
                "valid": None
                # "test": test_llm_features,
                # "valid": valid_llm_features
            }

            llm_text_wise_pert[pert_n] = {
                "train": train_llm_text,
                "test": test_llm_text,
                "valid": valid_llm_text
            }

        print("warning: read datas completed!")

        return dataset_wise_pert, llm_features_wise_pert, llm_text_wise_pert

    def get(self, configs, load_pre_saved, rewrite=False):

        cl_dataset = {}
        taskcla = []

        if not os.path.exists(load_pre_saved) or rewrite:

            dataset_wise_pert, llm_features_wise_pert, llm_text_wise_pert = self.read_datas()

            for idx, pert_n in enumerate(tqdm(configs['ordered_tasks'], desc="processing...")):
                cl_dataset[idx] = {}
                cl_dataset[idx]['name'] = "-".join([pert_n, str(idx)])
                cl_dataset[idx]['ncla'] = 2
                for split in ['train', 'valid', 'test']:
                    tmp_dataset = ForsaveDataset(
                        datas=dataset_wise_pert[pert_n][split],
                        configs=configs,
                        llm_features=llm_features_wise_pert[pert_n][split],
                        llm_text=llm_text_wise_pert[pert_n][split]
                    )
                    cl_dataset[idx][split] = {'input': [], 'label': [], 'llm_feature': [], 'llm_input': []}
                    for inputs, labels, llm_feature, llm_input in tmp_dataset:
                        cl_dataset[idx][split]["input"].append(inputs)
                        cl_dataset[idx][split]["label"].append(labels)
                        # if split == 'train':
                        cl_dataset[idx][split]['llm_feature'].append(llm_feature)
                        cl_dataset[idx][split]['llm_input'].append(llm_input)

                # save
                for split in ['train', 'valid', 'test']:
                    saved_path = os.path.join(load_pre_saved, pert_n)
                    if not os.path.exists(saved_path):
                        os.makedirs(saved_path)

                    torch.save(
                        cl_dataset[idx][split]['input'],
                        os.path.join(
                            saved_path,
                            "_".join([split, pert_n, 'input.bin'])
                        )
                    )
                    torch.save(
                        cl_dataset[idx][split]['label'],
                        os.path.join(
                            saved_path,
                            "_".join([split, 'label.bin'])
                        )
                    )
                    # if split == 'train':
                    torch.save(
                        cl_dataset[idx][split]['llm_feature'],
                        os.path.join(
                            saved_path,
                            "_".join([split, 'llm_feature.bin'])
                        )
                    )
                    torch.save(
                        cl_dataset[idx][split]['llm_input'],
                        os.path.join(
                            saved_path,
                            "_".join([split, 'llm_input.bin'])
                        )
                    )

            print("warning: processed and save completed!")
        else:
            for idx, pert_n in enumerate(tqdm(configs['ordered_tasks'], desc='loading datas...')):
                cl_dataset[idx] = dict.fromkeys(['name', 'ncla', 'train', "valid", 'test'])

                cl_dataset[idx]['name'] = "-".join([pert_n, str(idx)])
                cl_dataset[idx]['ncla'] = 2
                # load
                for split in ['train', 'valid', 'test']:
                    cl_dataset[idx][split] = {'input': [], 'label': [], "llm_feature": [], 'llm_input': []}
                    cl_dataset[idx][split]['input'] = torch.load(
                        os.path.join(
                            load_pre_saved,
                            pert_n,
                            "_".join([split, pert_n, 'input.bin'])
                        ),
                    )
                    cl_dataset[idx][split]['label'] = torch.load(
                        os.path.join(
                            load_pre_saved,
                            pert_n,
                            "_".join([split, 'label.bin'])
                        ),
                    )

                    # if split == 'train':
                    cl_dataset[idx][split]['llm_feature'] = torch.load(
                        os.path.join(
                            load_pre_saved,
                            pert_n,
                            "_".join([split, 'llm_feature.bin'])
                        ),
                    )

                    cl_dataset[idx][split]['llm_input'] = torch.load(
                        os.path.join(
                            load_pre_saved,
                            pert_n,
                            "_".join([split, 'llm_input.bin'])
                        ),
                    )

            print("warning: load datas completed!")

        n = 0
        for task in cl_dataset.keys():
            taskcla.append((task, cl_dataset[task]['ncla']))
            n += cl_dataset[task]['ncla']

        cl_dataset['ncla'] = n

        return cl_dataset, taskcla
