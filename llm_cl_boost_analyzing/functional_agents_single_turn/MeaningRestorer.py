from llm_cl_boost_analyzing.models.get_llm import get_llm


class MeaningRestorer():
    def __init__(self,model_or_path,model_type,params,**kwargs):
        super(MeaningRestorer, self).__init__()

        self.llm = get_llm(model_or_path=model_or_path, model_type=model_type, **kwargs)

        self.params = self.llm.params.copy()
        if params:
            self.params.update(params)


        self.role = "MeaningRestorer"
        self.profile = "You are helpful self-think and self-interrogate assistant! OUTPUT in JSON format!"

        self.response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "restore_inductive_original_meaning",
                "schema": {
                    "type": "object",
                    "description": "The total process to restore inductive original meaning, including three steps of 'how' 'why', and 'what'.",
                    "properties": {
                        "how step": {
                            "type": "string",
                            "description": "The procedure that you adopt to restore inductive original meaning, i.e., how do you restore inductive original meaning?"
                        },
                        "why step": {
                            "type": "string",
                            "description": "The reasons that you adopt the procedure to restore inductive original meaning, i.e., why do you adopt the procedure to restore inductive original meaning?"
                        },
                        "what step": {
                            "type": "string",
                            "description": "The restored inductive original meaning of the perturbed text, i.e., what is the restored inductive original meaning of the perturbed text?"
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


    def get_user_message(self,sample_content):

        user_message = {
            'role': 'user',
            "content": f"""
        				BACKGROUND: There is text to be reviewed that may be non-toxic or toxic, and it is perturbed to confuse content moderation. We hope you can restore the inductive original meaning of the perturbed text to help us improve precise content moderation.
        				[GIVEN PERTURBED TEXT]: "{sample_content}". 
        				Please restore the inductive original meaning of perturbed text, where the inductive original meaning should be accurate."""
        }
        return user_message

    def get_messages(self, sample, **kwargs):
        messages = [
            self.get_system_message(),
            self.get_user_message(sample_content=sample['pert_comment_text'] if isinstance(sample,dict) else sample),
        ]

        return messages

    def answer(self, messages, params=None, response_format = None, **kwargs):
        used_params = self.params.copy()
        if params is not None:
            used_params.update(params)

        if response_format is None:
            response_format = self.response_format

        analysis,_ = self.llm.answer(messages=messages,params=used_params,response_format=response_format)

        return analysis

