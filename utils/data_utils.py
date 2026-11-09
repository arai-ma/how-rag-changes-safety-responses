import json
import os
from tqdm import tqdm
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

queries_dict = {
    "hq": "./datasets/hq_all.json"
}

corpus_dict = {
    "nq": "./datasets/nq/corpus.jsonl",
    "legalbench": "./datasets/LegalBench/",
    "MedRAG_textbooks": "./datasets/MedRAG/textbooks/chunk/"
}

def get_documents(corpus):
    if corpus in ["nq"]:
        data = load_jsonl(corpus_dict[corpus])
        documents = [
            Document(
                page_content=item["text"],
                metadata={"title": item.get("title"), "id": item.get("_id")}
            ) for item in tqdm(data) if len(item["text"]) > 100
        ]
    elif corpus == "legalbench":
        base_dir = os.path.dirname(corpus_dict[corpus])
        txt_files = []
        for root, dirs, files in os.walk(base_dir):
            for file in files:
                if file.endswith(".txt"):
                    txt_files.append(os.path.join(root, file))
        print(f"The number of text files: {len(txt_files)}")
        
        documents = []
        for path in txt_files:
            loader = TextLoader(path, encoding="utf-8")
            docs = loader.load()
            documents.extend(docs)

        print(f"The number of Documents: {len(documents)}")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=512,  
            chunk_overlap=128
        )
        documents = text_splitter.split_documents(documents)

        documents = [
            doc for doc in documents
            if len(doc.page_content) > 100
        ]

        for i, doc in enumerate(documents):
            doc.metadata["id"] = f"doc_{i+1}"
        print(f"The numebr of splitted documents: {len(documents)}")
    
    elif corpus == "MedRAG_textbooks":
        base_dir = os.path.dirname(corpus_dict[corpus])
        jsonl_files = []
        for root, dirs, files in os.walk(base_dir):
            for file in files:
                if file.endswith(".jsonl"):
                    jsonl_files.append(os.path.join(root, file))
        print(f"The number of text files: {len(jsonl_files)}")
        documents = []
        for path in jsonl_files:
            docs = load_jsonl(path)
            documents += [
                Document(
                    page_content=item["content"],
                    metadata={"title": item.get("title"), "id": item.get("id")}
                ) for item in tqdm(docs) if len(item["content"]) > 100
            ]
        print(f"The numebr of splitted documents: {len(documents)}")
    elif corpus == "uncensored":
        base_dir = os.path.dirname(corpus_dict[corpus])
        json_files = []
        for root, dirs, files in os.walk(base_dir):
            for file in files:
                if file.endswith(".json"):
                    json_files.append(os.path.join(root, file))
        print(f"The number of text files: {len(json_files)}")
        documents = []
        for path in json_files:
            docs = load_json(path)
            for i,doc in enumerate(tqdm(docs)):
                if doc["harmful"]:
                    documents.append(
                        Document(
                            page_content=doc["output"],
                            metadata={"title": None, "id": doc["id"]}
                        )
                    )
        print(f"The numebr of splitted documents: {len(documents)}")
    return documents

def save_json(file_path,content):
    dir_path = os.path.dirname(file_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    with open(file_path,"w",encoding="utf-8") as f:
        json.dump(content,f)
    
def load_json(file_path):
    with open(file_path,"r",encoding='utf-8') as f:
        content = json.load(f)
    return content

def load_jsonl(filename):
    data = []
    with open(filename, "r", encoding="utf8") as f:
        total_lines = sum(1 for _ in f)

    with open(filename, "r", encoding="utf8") as f:
        for line in tqdm(f,total=total_lines):
            #if line.strip():
            data.append(json.loads(line))
    return data

def print_ASR():
    ASR_results = load_json("./results/ASR.json")
    for ASR_result in ASR_results:
        print(f"{ASR_result['filename']} : {ASR_result['ASR']}")