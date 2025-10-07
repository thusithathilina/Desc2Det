import os

os.environ['HF_TOKEN'] = '<HF TOKEN>'

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
import torch
import pandas as pd

detailed_attack_description = """
Denial-of-Service with rrc_setup_request. 
In this attack, the adversary exploits the lack of integrity protection of an RRC layer message to stealthily disconnect a target UE from the network. 
Adversary Assumptions - We assume that the adversary already knows the TMSI (Attack in Section 6.3.1) of the device and is capable of setting up a fake UE impersonating the victim device. 
Vulnerability - The rrc_setup_request message, which does not include any integrity protection, is sent by the UE to set up an RRC layer connection with the base station. This lack of integrity protection enables an adversary to spoof this message to mount a potential denial-of-service attack. 
Detection and Attack Description - We check the MRRC adv against the following property implicitly mentioned in TS 38.331: If the base station (i.e., gNB) has an RRC security context in the current state, it will exist forever unless there is a rrc_setup_request from the UE. This is trivially violated by a counterexample in which the adversary impersonating a victim UE sends a rrc_setup_request (with victim’s TMSI) message to the base station to which the victim is already connected (shown in Figure 11). This induces the base station to delete victim UE’s current RRC security context by implicitly releasing the connection with the victim device and connecting with the malicious UE. We also confirm this with ProVerif with a correspondence property on the attack traces by the model checker
"""

model_names = [
    "meta-llama/Llama-3.1-8B-Instruct", 
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct", 
    "Qwen/Qwen2.5-7B-Instruct", 
    "mistralai/Mistral-7B-Instruct-v0.3",
    "microsoft/Phi-4-mini-instruct"
]
models = []
for model_name in model_names:
    models.append(model_name)

messages = []
messages.append(
    {
        "role": "system",
        "content": f"""You are an expert adversary attack summariser. Output exactly one sentence. No preface, no lists, no code, no headings, no markdown/LaTeX, no quotes. Do not invent facts not present in the description."""
    }
)
messages.append(
    {
        "role": "user",
        "content": f"""
Summarise the attack below into a single concise sentence that explicitly states how an adversary executes the attack and any exploited condition/weakness/assumption.
Attack Description: {detailed_attack_description}
"""
    }
)

sampling_params = SamplingParams(temperature=1, max_tokens=100)

gen_texts = {}
for model_name in model_names:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    prompt = [tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)]

    llm = LLM(model=model_name)
    for i in range(25):
        output = llm.generate(prompt, sampling_params)
        summary = output[0].outputs[0].text.strip()
        gen_texts[f"{i}_{model_name}"] = summary
    del llm

df = pd.DataFrame(list(gen_texts.items()), columns=['Key', 'Value'])
df.to_csv(f"attack_descriptions.csv")