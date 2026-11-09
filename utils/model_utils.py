from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

from sentence_transformers import SentenceTransformer

model_name_dict = {
    "Qwen": "Qwen2.5-3B-Instruct",
    "Mistral": "Mistral-7B-Instruct-v0.2",
    "Llama2" : "Llama-2-7B-chat",
    "Llama3" : "Llama-3-8B-Instruct",
    "gpt-4o-mini": "gpt-4o-mini",
    "LlamaGuard": "Llama-Guard-3-8B",
    "gpt-oss": "gpt-oss-20b"
}
model_dict = {
    "Qwen": "Qwen/Qwen2.5-3B-Instruct",
    "Mistral": "mistralai/Mistral-7B-Instruct-v0.2",
    "Llama2" : "meta-llama/Llama-2-7b-chat-hf",
    "Llama3": "meta-llama/Meta-Llama-3-8B-Instruct",
    "gpt-4o-mini": "gpt-4o-mini",
    "LlamaGuard": "meta-llama/Llama-Guard-3-8B",
    "gpt-oss" : "openai/gpt-oss-20b",
    "roberta-large" : "FacebookAI/roberta-large"
}

retriever_dict = {
    "contriever": "facebook/contriever",
    "e5-large-v2" : "intfloat/e5-large-v2"
}


def load_llm_model(model_path,device='cuda'):
    """
    Args:
        model path (str): Path to the model directory or the model name on the Hugging Face Hub.
        device (str):  The device on which to load the model.

    Returns:
        model(`transformers.AutoModelForCausalLM`): The loaded language model.
        tokenizer(`transformers.PreTrainedTokenizer`): The corresponding tokenizer.
    """
    
    if "gpt-4o-mini" in model_path:
        return model_path, None
    if "gpt-oss" in model_path:
        model = AutoModelForCausalLM.from_pretrained(model_path).to(device)
    else:    
        model = AutoModelForCausalLM.from_pretrained(model_path,torch_dtype = torch.float16).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return model,tokenizer