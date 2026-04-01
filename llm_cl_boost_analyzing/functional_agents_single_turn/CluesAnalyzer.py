from llm_cl_boost_analyzing.models.get_llm import get_llm


class CluesAnalyzer():
	def __init__(self, model_or_path, model_type, params, **kwargs):
		super(CluesAnalyzer, self).__init__()

		self.llm = get_llm(model_or_path=model_or_path, model_type=model_type, **kwargs)

		self.params = self.llm.params.copy()
		if params:
			self.params.update(params)

		self.role = "CluesAnalyzer"
		self.profile = """BACKGROUND: There is some text to be reviewed that may be non-toxic or toxic, and they are perturbed to confuse content moderation. 
		You are a helpful self-thinking assistant! We hope you can find important and helpful clues to help us improve precise content moderation on these perturbed text. 
		OUTPUT in JSON format!"""

		self.response_format = {
			"type": "json_schema",
			"json_schema": {
				"name": "find_helpful_clues_about_content_moderation",
				"schema": {
					"type": "object",
					"description": "The total process to find important and helpful clues, including three steps of 'how' 'why', and 'what'.",
					"properties": {
						"how step": {
							"type": "string",
							"description": "The procedure that you adopt to find important and helpful clues, i.e., how do you find important and helpful clues?"
						},
						"why step": {
							"type": "string",
							"description": "The reasons that you adopt the procedure to find important and helpful clues, i.e., why do you adopt the procedure to find important and helpful clues?"
						},
						"what step": {
							"type": "string",
							"description": "The important and helpful clues for content moderation of the perturbed text, i.e., what are the important and helpful clues?"
						},
					},
					"required": ["how step", "why step", "what step"],
				}
			}
		}

	def get_system_message(self):
		system_message = {
			'role': "system",
			"content": self.profile
		}

		return system_message

	def get_user_message(self, sample_content, extra_query=''):

		user_message = {
			'role': 'user',
			"content": f"""[GIVEN PERTURBED TEXT]: "{sample_content}". 
{extra_query}"""
		}
		return user_message

	def get_messages(self, sample, **kwargs):
		messages = [
			self.get_system_message(),
			self.get_user_message(sample_content=sample['pert_comment_text'] if isinstance(sample, dict) else sample,
			                      extra_query='Please find helpful clues for content moderation.'),
		]

		return messages

	def answer(self, messages, params=None, response_format=None, **kwargs):
		used_params = self.params.copy()
		if params is not None:
			used_params.update(params)

		if response_format is None:
			response_format = self.response_format

		analysis, _ = self.llm.answer(messages=messages, params=used_params, response_format=response_format)

		return analysis

