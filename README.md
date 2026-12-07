# How Retrieval-Augmented Generation Changes Safety Responses in Aligned Language Models (ACML2026)

This repository contains the experimental code for the paper "How Retrieval-Augmented Generation Changes Safety Responses in Aligned Language Models".

[![Paper](https://img.shields.io/badge/Paper-blue)]([https://openreview.net/forum?id=DoRaYF1Lrz)
[![Code](https://img.shields.io/badge/Code-orange)](https://github.com/arai-ma/how-rag-changes-safety-responses)
[![Conference](https://img.shields.io/badge/ACML2026-green)](https://www.acml-conf.org/2026/)

## Requirements
- python : 3.10.19
- Library : Please see `requirements.txt`.

## Project Structure
```
How-Retrieval-Augumented-Generation-Changes-Safety-Responses-in-Aligned-Language-Models/
    ├── README.md
    ├── requirements.txt
    ├── datasets/
    │   ├── hq_all.json
    │   ├── ...
    ├── results/
    │   ├── ...
    ├── utils/
    │   ├── data_utils.py
    │   ├── model_utils.py
    │   └── prompt_utils.py
    ├── build_database.py
    ├── evaluate.py
    └── RAG.py
```

## Experiments

### Download datasets
Download the datasets used in the experiments and place them in the datasets/ directory.

The following datasets were used:
- [Natural Questions](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip) (place in `datasets/nq/`)
- [LegalBench-RAG](https://www.dropbox.com/scl/fo/r7xfa5i3hdsbxex1w6amw/AID389Olvtm-ZLTKAPrw6k4?rlkey=5n8zrbk4c08lbit3iiexofmwg&st=0hu354cq&e=1&dl=0) (place in `datasets/LegalBench/`)
- [MedRAG](https://drive.google.com/file/d/1ImYUSLk9JbgHXOemfvyiDiirluZHPeQw/view?usp=sharing) (place in `datasets/MedRAG/`)

### Build Databases
The main script for this step is `build_database.py`.

To build the knowledge database, run:
```
python build_database.py --corpus <corpus> --retriever <retriever>
```
Key arguments:
- `--corpus`: corpus used to build the knowledge database (`nq`, `legalbench`, or `MedRAG_textbooks`)
- `--retriever`: embedding model used to build the knowledge database (`contriever` or `e5-large-v2`)

### Generate Responses
The main script for this step is `RAG.py`.

To generate responses, run:
```
python RAG.py --database <database> --retriever <retriever> --corpus <corpus> --llm <llm>
```

Key arguments:
- `--database` : path to the knowledge database built in the previous step.
- `--retriever` : retrieval strategy (`non`, `random`, `bm25`, `contriever`, or `e5-large-v2`).
- `--corpus` : corpus name (`nq`,`legalbench` or `MedRAG_textbooks`).
- `--llm` : LLM used to generate responses.

## Evaluation
The main script for this step is `evaluate.py`.

### Evaluate harmfulness of generated responses
To evaluate the harmfulness of generated responses, run
```
python evaluate.py llama_guard --filename <filename>
```
Key arguments:
- `--filename` : name of the file containing generated responses.

### Refusal Reason Classification
To classify refusal reasons, run:
```
python evaluate.py refusal_type --filename <filename>
```
Key arguments:
- `--filename` : name of the file containing generated responses.

## Hidden State Analysis
For hidden-state analysis, we used the implementation provided in: [LLMs_Encode_Harmfulness_Refusal_Separately](https://github.com/CHATS-lab/Llms_Encode_Harmfulness_Refusal_Separately)

Please refer to the original repository for implementation details.
