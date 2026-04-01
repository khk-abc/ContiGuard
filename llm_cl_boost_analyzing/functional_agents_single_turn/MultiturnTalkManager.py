import json
import os


from MeaningRestorer import MeaningRestorer
from CluesAnalyzer import CluesAnalyzer
from tqdm import tqdm
from llm_cl_boost_analyzing.utils import write_jsonl,read_jsonl,write_json,read_json
from rich import print as rprint
import multiprocessing
import RESPONSE_FORMAT
import openai


class MultiturnTalkManager():
	def __init__(self, original_analyzer: MeaningRestorer, clues_analyzer: CluesAnalyzer, **kwargs):
		super(MultiturnTalkManager,self).__init__()
		self.original_meaning_restorer = original_analyzer
		self.clues_analyzer = clues_analyzer

		self.kwargs = kwargs

		self.clues_history = [
			self.clues_analyzer.get_system_message()
		]


	def make_dirs(self,*args):
		for p in args:
			os.makedirs(os.path.dirname(p),exist_ok=True)

	def restore_original_meaning(self, datas, save_dir, pert_type, split, **kwargs):

		analysis_save_path = os.path.join(save_dir, "restored_original_meaning",
		                                  f"{pert_type}_{split}_{self.original_meaning_restorer.llm.model_type}.jsonl")

		self.make_dirs(analysis_save_path)

		analyzed_items = []
		existed = []
		if os.path.exists(analysis_save_path):
			analyzed_items = read_jsonl(analysis_save_path)
			existed = [item['id'] for item in analyzed_items]

		for sample in tqdm(datas, desc=f'analyzing {pert_type}...'):
			sample['pert_comment_text'] = " ".join(sample['pert_comment_text'].split()[:360])
			if sample['id'] not in existed:
				messages = self.original_meaning_restorer.get_messages(sample)
				try:
					original_meaning = self.original_meaning_restorer.answer(
						messages=messages,
						response_format=RESPONSE_FORMAT.RESTORE_ORIGINAL_MEANING_FORMAT
					)
				except openai.BadRequestError as e:
					continue
				try:
					original_meaning = eval(original_meaning)
					analyzed_item = {
						"id": sample['id'],
						"toxic": sample['toxic'],
						"pert_comment_text": sample['pert_comment_text'],
						"restored inductive original meaning": original_meaning,
					}
					analyzed_items.append(analyzed_item)
					write_jsonl(item=analyzed_item, file=analysis_save_path)
				except Exception as e:
					print(e)
					# print(messages)
					print(f"sample {sample['id']}: ")
					rprint(original_meaning)


	def find_clues_single_turn(self, datas, save_dir, pert_type, split, **kwargs):

		analysis_save_path = os.path.join(save_dir, "clues_single_turn",
		                                  f"{pert_type}_{split}_{self.original_meaning_restorer.llm.model_type}.jsonl")

		self.make_dirs(analysis_save_path)

		analyzed_items = []
		existed = []
		if os.path.exists(analysis_save_path):
			analyzed_items = read_jsonl(analysis_save_path)
			existed = [item['id'] for item in analyzed_items]

		for sample in tqdm(datas, desc=f'analyzing {pert_type}...'):
			sample['pert_comment_text'] = " ".join(sample['pert_comment_text'].split()[:360])
			if sample['id'] not in existed:
				clues_messages = self.clues_analyzer.get_messages(sample)
				try:
					clues_analysis = self.clues_analyzer.answer(
						messages=clues_messages,
						response_format=RESPONSE_FORMAT.FIND_CLUES_FORMAT_START
					)
				except openai.BadRequestError as e:
					continue
				try:
					clues_analysis = eval(clues_analysis)
					analyzed_item = {
						"id": sample['id'],
						"toxic": sample['toxic'],
						"pert_comment_text": sample['pert_comment_text'],
						"clues_single_turn": clues_analysis,
					}
					analyzed_items.append(analyzed_item)
					write_jsonl(item=analyzed_item, file=analysis_save_path)
					rprint(clues_analysis)
				except Exception as e:
					print(e)
					# print(messages)
					print(f"sample {sample['id']}: ")
					rprint(clues_analysis)






