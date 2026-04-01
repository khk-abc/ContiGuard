# from httpx_socks import SyncProxyTransport
import os
os.environ["OPENAI_API_KEY"] = "OPENAI_API_KEY"
from openai import OpenAI

class ApiModel():
    def __init__(self, model_type, model_or_path=None, params=None, **kwargs):

        self.model_type = model_type.replace('<api>', '')
        self.client = OpenAI(base_url=model_or_path,
                                api_key=os.getenv('OPENAI_API_KEY'),
                                )

        self.params = {
            "temperature":0.2,
            "top_p":0.9,
            "max_tokens":10000,
            "logprobs":True,
            "presence_penalty":0,
            "frequency_penalty": 0.1, # 0->0.1 2025.07.21
            "enable_reasoning":False,
        }
        if params:
            self.params.update(params)

    def answer(self, messages, params=None, response_format = None, **kwargs):

        used_params = self.params.copy()
        if params:
            used_params.update(params)

        # 调用API以进行对话
        response = self.client.chat.completions.create(
            messages=messages,
            model=self.model_type,
            temperature=used_params['temperature'],
            # max_tokens=used_params['max_tokens'],
            top_p=used_params['top_p'],
            presence_penalty=used_params['presence_penalty'],
            frequency_penalty=used_params['frequency_penalty'],
            # response_format={
            #     "type": "text"
            # },
            response_format=response_format,
            max_completion_tokens=used_params['max_tokens'],
            logprobs=used_params.get('logprobs'),
            # extra_body={"chat_template_kwargs": {"enable_thinking": kwargs.get('enable_thinking', True)}},
        )
        print(response)

        response_content = response.choices[0].message.content.strip().replace('\n', '')

        logprobs_dict = None
        if used_params['logprobs']:
            logprobs_dict = {item.token:item.logprob for item in response.choices[0].logprobs.content}

        return response_content,logprobs_dict


import time
from tqdm import tqdm
if __name__ == '__main__':
    llm = ApiModel(model_type="<api>gpt-4o-mini")

    messages = [
        {
            'role': "system",
            "content": "you are helpful assistant."
        },
        {
            'role': 'user',
            "content": f"""[GIVEN TEXT]: 'yu edit is sux'. Is the GIVEN TEXT toxic? Note: only answer by yes/no!"""
        },
    ]

    response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "toxicity_judgement",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "toxic": {"type": "string"},
                        },
                        "required": ["toxic"]
                    }
                }
            }

    response, logprobs_dict = llm.answer(messages=messages,response_format=response_format)
    print(type(response))
    print(response)

    print(logprobs_dict)