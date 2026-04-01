from httpx_socks import SyncProxyTransport
import os
os.environ["OPENAI_API_KEY"] = "OPENAI_API_KEY"
from openai import OpenAI

class ChatGPT():
    def __init__(self, model_type, model_or_model_path=None, **kwargs):
        assert "<api>" in model_or_model_path

        self.model_type = model_type

        self.api_key = model_or_model_path.split("<chatgpt_api>")[-1]
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
        )

    def answer(self, messages, params):
        # 调用API以进行对话
        response = self.client.chat.completions.create(
            messages=messages,
            model=self.model_type,
            temperature=params['temperature'],
            max_tokens=params['max_tokens'],
            top_p=params['top_p'],
        )

        response = response.choices[0].message.content.strip().replace('\n', '')

        return response,None