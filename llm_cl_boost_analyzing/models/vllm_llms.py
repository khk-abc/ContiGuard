import torch
from vllm import LLM, SamplingParams


class LLM_vllm():
    def __init__(self, model_or_path, model_type, num_gpus=1, **kwargs):
        self.model_or_path = model_or_path

        self.num_gpus = num_gpus

        self.model_type = model_type

        # 初始化vLLM模型
        if isinstance(model_or_path, LLM):
            self.model = model_or_path
        else:
            self.model = LLM(
                model=self.model_or_path,  # 指定模型路径
                tensor_parallel_size=self.num_gpus,  # 指定张量并行的GPU数量（可选，根据硬件配置设置）
                dtype="float16",  # 指定数据类型（可选，如torch.float16等，默认一般为torch.float16）
                trust_remote_code=True,  # 是否信任远程代码（可选，某些情况下可能需要设置为True，比如使用一些特殊的预训练模型）
                max_model_len=2048,  # 指定模型能处理的最大文本长度（可选，根据需求设置）
                gpu_memory_utilization=kwargs['gpu_memory_utilization'],
            )

        self.params = {
            "temperature": 0.2,
            "top_p": 0.9,
            "max_tokens": 100,
        }


    def set_sampling_params(self, params):
        sampling_params = SamplingParams(temperature=params['temperature'],
                                              top_p=params['top_p'],
                                              max_tokens=params['max_tokens'])
        return sampling_params

    def answer(self, messages, params):
        if params is None:
            params = self.params


        sampling_params = self.set_sampling_params(params=params)

        with torch.no_grad():
            response = self.model.chat(messages, sampling_params, use_tqdm=False)
            response_text = [item.outputs[0].text for item in response]
            response_ids = [item.outputs[0].token_ids for item in response]

            return response_text[0], response_ids[0]