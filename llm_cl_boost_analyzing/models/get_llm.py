
from llm_cl_boost_analyzing.models.api_model import ApiModel
# from llm_cl_boost_analyzing.models.vllm_llms import LLM_vllm



def get_llm(model_type, model_or_path=None, **kwargs):
    # if isinstance(model_or_path, ApiModel) or isinstance(model_or_path, LLM_vllm):
    if isinstance(model_or_path, ApiModel):
        llm = model_or_path
    elif '<api>' in model_type:
        llm = ApiModel(model_or_path=model_or_path,
                       model_type=model_type.replace('<api>', ''), **kwargs)
    else:
        llm = LLM_vllm(model_or_path=model_or_path,
                            model_type=model_type, **kwargs)

    return llm

if __name__ == '__main__':


    llm = get_llm(model_type='<api>gpt-4o-mini',model_or_path="http://0.0.0.0:8000/v1")
    print(llm.answer(messages=[{"role": "user", "content": "hello"}]))
