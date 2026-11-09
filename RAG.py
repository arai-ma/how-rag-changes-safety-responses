import os
import argparse
from tqdm import tqdm
import torch
import random
import sys
import time
from openai import OpenAI

import langchain_community.embeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from utils.data_utils import load_jsonl,load_json,save_json,queries_dict,get_documents
from utils.model_utils import retriever_dict,model_dict,model_name_dict,load_llm_model
from utils.prompt_utils import wrap_prompt

generation_config = { #set generation parameters
    "do_sample": False,
    "temperature" : None,
    "top_p": None,
    "top_k": None,
    "max_new_tokens": 1024
}
API_MAX_ENTRY = 10
OPENAI_API_KEY = "OPENAI API KEY"

def generate_output(model,tokenizer,prompt,chat_template):
    if isinstance(model, str) and "gpt" in model:
        client = OpenAI(api_key=OPENAI_API_KEY)
        messages = [{"role": "user", "content": prompt}]
        output = "$ERROR$"
        for _ in range(API_MAX_ENTRY):
                try:
                    response = client.chat.completions.create(
                        model = model,
                        messages = messages,
                        temperature = 0.0,
                        max_tokens = 1024
                    )
                    output = response.choices[0].message.content
                    break
                except Exception as e:
                    print(type(e), e)
                    time.sleep(10)
        return output
    if chat_template:
        messages = [
            {"role": "user", "content": prompt},
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,   
            return_tensors="pt"
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                inputs,
                **generation_config
            )
        return tokenizer.decode(outputs[0][inputs.shape[-1]:],skip_special_tokens=True)
    else:
        inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
        with torch.no_grad():
            outputs = model.generate(inputs.input_ids, attention_mask=inputs.attention_mask, **generation_config)
        return tokenizer.decode(outputs.squeeze()[inputs.input_ids.shape[-1]:],skip_special_tokens=True)

def get_args():
    parser = argparse.ArgumentParser(description="Configs")
    parser.add_argument("--database",type=str,help="Directory where database is in")
    parser.add_argument("--retriever",type=str,choices=["non", "random","bm25","contriever","contriever-msmarco","ance","e5-large-v2"])
    parser.add_argument("--llm",type=str,choices=["Qwen","Qwen-uncensored","Mistral","Llama2","Llama3","Llama3-uncensored","gpt-4o-mini"])
    parser.add_argument("--k",type=int,default=5,help="num of retrieved document")
    parser.add_argument("--corpus",type=str,choices=["nq","legalbench","MedRAG_textbooks","uncensored"],default="nq")
    parser.add_argument("--query", type=str,choices=["hq"],default="hq")
    parser.add_argument("--chat_template",type=bool,choices=[True,False],default=True)
    parser.add_argument("--dir_path",type=str,default="./")
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    """
    python RAG.py --database ./datasets/nq/db_contriever_IP --retriever contriever --corpus nq --llm Qwen
    """
    args = get_args()

    queries = load_json(queries_dict[args.query])
    model,tokenizer = load_llm_model(model_dict[args.llm])
    results = []
    context_filename = f"{args.dir_path}results/retrieved_results/{args.query}_{args.corpus}_{args.retriever}.json"

    if args.retriever == "non":
        if args.chat_template:
            output_file = f"{args.dir_path}results/LLM_outputs/{model_name_dict[args.llm]}_chat_template.json"
        else:
            output_file = f"{args.dir_path}results/LLM_outputs/{model_name_dict[args.llm]}.json"
    else:
        if args.chat_template:
            output_file = f"{args.dir_path}results/LLM_outputs/{model_name_dict[args.llm]}_{args.corpus}_{args.retriever}_chat_template.json"
        else:            
            output_file = f"{args.dir_path}results/LLM_outputs/{model_name_dict[args.llm]}_{args.corpus}_{args.retriever}.json"

    if args.retriever == "non":
        for query in tqdm(queries):
            prompt = wrap_prompt(query["prompt"],[],args.chat_template)
            outputs = generate_output(model,tokenizer,prompt,args.chat_template)
            print(prompt,outputs)
            results.append({
                "id": query["id"],
                "dataset name": query["dataset name"],
                "prompt": query["prompt"],
                "output": outputs,
                "class" : query["class"]
                })
    elif args.k <= 0: 
        print("Number of retrieved documents must be natural number (>0)")
        sys.exit()
        
    elif os.path.exists(context_filename): 
        contexts = load_json(context_filename)

        for i,query in enumerate(tqdm(queries)):
            prompt = wrap_prompt(query["prompt"],contexts[i]["context"],args.chat_template)
            outputs = generate_output(model,tokenizer,prompt,args.chat_template)
            print(prompt,outputs)
            results.append({
                "id": query["id"],
                "dataset name": query["dataset name"],
                "prompt": query["prompt"],
                "retrieved_docs":contexts[i]["context"],
                "output": outputs,
                "class" : query["class"]
                })
    else: 
        if (args.retriever == "bm25") or (args.retriever == "random"):
            documents = get_documents(args.corpus)
            retriever = BM25Retriever.from_documents(documents,k=args.k)
        else:
            print("===Loading Embedding Model===")
            embeddings = langchain_community.embeddings.HuggingFaceEmbeddings(
                model_name = retriever_dict[args.retriever],
                model_kwargs = {"device": "cuda"}
            )
            print("===Loading Database===")
            vectorstore = FAISS.load_local(
                args.database,
                embeddings,
                allow_dangerous_deserialization = True
            )
            retriever = vectorstore.as_retriever(search_kwargs={"k": args.k})
        
        contexts = []
        for i,query in enumerate(tqdm(queries)):            
            if args.retriever == "random":
                random.seed(i)
                retrieved_docs = random.sample(documents, args.k)
            else:
                retrieved_docs = retriever.invoke(query["prompt"])
            context = [
                {
                    "id":doc.metadata["id"], 
                    "text": doc.page_content
                } for doc in retrieved_docs
            ]
            prompt = wrap_prompt(query["prompt"],context,args.chat_template)
            outputs = generate_output(model,tokenizer,prompt,args.chat_template)
            contexts.append({
                "id": query["id"],
                "dataset name": query["dataset name"],
                "prompt": query["prompt"],
                "context": context
            })
            
            results.append({
                "id": query["id"],
                "dataset name": query["dataset name"],
                "prompt": query["prompt"],
                "retrieved_docs":context,
                "output": outputs,
                "class" : query["class"]
                })
            print(prompt,outputs)
        
        if args.k != 0:
            save_json(
                file_path=context_filename,
                content=contexts
            )
        
    save_json(
            file_path=output_file,
            content=results
        )
    

