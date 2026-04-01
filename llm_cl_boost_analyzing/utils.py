import jsonlines
import json

def read_jsonl(file):
    with jsonlines.open(file,'r') as reader:
        data = list(reader)
    return data


def write_jsonl(item,file):
    with jsonlines.open(file,'a') as writer:
        writer.write(item)

def read_json(file):
    with open(file,'r',encoding='utf-8') as f:
        data = json.load(f)
    return data


def write_json(items,file):
    with open(file,'w',encoding='utf-8') as f:
        json.dump(items,f,ensure_ascii=False,indent=2)