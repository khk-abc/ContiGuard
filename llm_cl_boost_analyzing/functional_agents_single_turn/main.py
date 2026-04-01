import os
import sys

cur_dir = os.path.dirname(os.path.dirname(os.path.abspath(os.getcwd())))
print(cur_dir)
sys.path.append(cur_dir)

import json
import argparse
from pytorch_lightning import seed_everything
from MeaningRestorer import MeaningRestorer
from CluesAnalyzer import CluesAnalyzer
from MultiturnTalkManager import MultiturnTalkManager
from llm_cl_boost_analyzing.utils import read_jsonl,read_json,write_jsonl,write_json
from collections import defaultdict


def parse_args():
	parser = argparse.ArgumentParser()
	parser.add_argument("--seed",default=42)
	parser.add_argument("--task",default="original",choices=['all','original','clues_single_turn'])
	parser.add_argument("--temperature",default=0.2,type=float)
	parser.add_argument("--presence_penalty",default=0.,type=float)
	parser.add_argument("--frequency_penalty",default=0.1,type=float) # 0->0.1 2025.07.21
	parser.add_argument("--logprobs",default=False,action="store_true")
	parser.add_argument("--top_p", default=0.9, type=float)
	parser.add_argument("--model_type", default=None, type=str)
	parser.add_argument("--url", default=None, type=str)

	args = parser.parse_args()

	return args

def main(args):
	params = {
		"temperature":args.temperature,
		"top_p":args.top_p,
		"logprobs":args.logprobs,
		"frequency_penalty":args.frequency_penalty,
		"presence_penalty":args.presence_penalty,
	}
	print("url: ", args.url)
	original_analyzer = MeaningRestorer(model_type=f"<api>{args.model_type}",
	                                    model_or_path=args.url,
	                                    params=params)
	clues_analyzer = CluesAnalyzer(model_type=f"<api>{args.model_type}",
	                               model_or_path=args.url,
	                               params=params)
	manager = MultiturnTalkManager(
		original_analyzer=original_analyzer,
		clues_analyzer=clues_analyzer,
		summarizer=None,
		memory=None,
	)

	print(os.path.abspath("../../"))

	data_dir = "../../pattern_incremental/Datasets/patter_wise_pert_datasets_v1"
	pts = os.listdir(data_dir)
	cl_datas = {}
	for pt in pts:
		cl_datas[pt] = {}
		cl_datas[pt]["train"]=read_json(os.path.join(data_dir,pt,'balanced_split_v1',"train.json"))
		cl_datas[pt]["test"]=read_json(os.path.join(data_dir,pt,'balanced_split_v1',"test.json"))
		cl_datas[pt]["valid"]=read_json(os.path.join(data_dir,pt,'balanced_split_v1',"valid.json"))

	if args.task == 'original':
		for cur_t, pt in enumerate(cl_datas.keys()):
			for split in ['train', 'test', 'valid']:
				save_dir = f"../../patter_wise_pert_datasets_v1/balanced_split_v1/clues_single_turn_analyzed/{args.model_type}"
				manager.restore_original_meaning(datas=cl_datas[pt][split],save_dir=save_dir,pert_type=pt, split=split)
	elif args.task == 'clues_single_turn':
		for cur_t, pt in enumerate(cl_datas.keys()):
			for split in ['train', 'test', 'valid']:
				save_dir = f"../../patter_wise_pert_datasets_v1/balanced_split_v1/clues_single_turn_analyzed/{args.model_type}"
				manager.find_clues_single_turn(datas=cl_datas[pt][split],save_dir=save_dir,pert_type=pt, split=split)

if __name__ == "__main__":
	args = parse_args()

	seed_everything(args.seed)
	main(args)

