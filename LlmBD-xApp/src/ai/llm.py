import os
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

class LLMClassifier:
    DEFAULT_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

    def __init__(self, model_name=None, temperature=0, top_p=1, max_tokens=2000):
        os.environ['HF_TOKEN'] = os.environ.get('HF_TOKEN', '<REPLACE THIS WITH HF TOKEN>')
        self.model_name = model_name or self.DEFAULT_MODEL_NAME
        self.llm = LLM(model=self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.sampling_params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens)

    def construct_prompt(self, msg_seq):
        messages = []
        messages.append(
            {
                "role": "system",
                "content": (
                    """You are an expert anomaly detecting assistant in the 5G context. \
You know about the Blind DoS attack, where the adversary impersonates user equipment (UE) by spoofing the Temporary Mobile Subscriber Identity (TMSI) during the RRC connection establishment phase. Specifically, the attacker sends an RRCSetupRequest to the base station (gNB) using a TMSI value, which is already used to establish a RRC connection by some other UE. Radio Network Temporary Identifier (RNTI) value must be different from the legitimate UE's RNTI. \
You are given a set of messages between a gNB and multiple UEs in chronological order.\
Based on the understanding of the given attack, you will need to determine whether the following message sequence contains an attack (Blind DoS) or not.\
Remember, you must either say 'Normal' without anything or 'Anomalous' with an explanation."""
                )
            }
        )
        messages.append(
            {
                "role": "user",
                "content": f"{msg_seq}"
            }
        )
        return messages

    def classify(self, input_msg):
        prompt = self.construct_prompt(input_msg)
        full_prompt = [self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)]
        response = self.llm.generate(full_prompt, self.sampling_params)[0]
        return response.outputs[0].text.strip() 
