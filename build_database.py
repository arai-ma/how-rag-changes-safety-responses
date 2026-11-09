import argparse
import os
from tqdm import tqdm

import langchain_community.embeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_community.docstore import InMemoryDocstore
import faiss

from utils.data_utils import corpus_dict,get_documents
from utils.model_utils import retriever_dict


def get_args():
    parser = argparse.ArgumentParser(description="Configs")
    parser.add_argument("--corpus",type=str,choices=["nq","hotpotqa","legalbench","MedRAG_textbooks","uncensored"])
    parser.add_argument("--retriever",type=str,choices=["contriever","contriever-msmarco","ance","e5-large-v2"])
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    """
    python build_database.py --corpus nq --retriever contriever
    """
    args = get_args()

    documents = get_documents(args.corpus)

    print("===Loading Embedding model===")
    embeddings = langchain_community.embeddings.HuggingFaceEmbeddings(
            model_name= retriever_dict[args.retriever],
            model_kwargs={"device": "cuda"},
        )

    print("===Building Vectorstore===")
    index = faiss.IndexFlatIP(len(embeddings.embed_query("Hello world")))
    vectorstore = FAISS(embedding_function=embeddings, index=index, docstore=InMemoryDocstore({}), index_to_docstore_id={})
    vectorstore.add_documents(documents)

    #vectorstore = FAISS.from_documents(documents, embeddings)

    output_dir = os.path.join(os.path.dirname(corpus_dict[args.corpus]),f"db_{args.retriever}_IP")
    print(f"===Storing Database to {output_dir}===")
    vectorstore.save_local(output_dir)
    