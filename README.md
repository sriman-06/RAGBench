# RAGBench: RAG Answer Quality Lab

RAGBench evaluates dense retrieval quality in Retrieval-Augmented Generation (RAG) pipelines. The current implementation covers document ingestion, chunking, embedding generation, FAISS indexing, and retrieval evaluation. End-to-end answer generation and a user-facing application are not implemented.

## Dataset
- 25 research papers across five categories, five papers per category.
- 519 processed pages and 997 text chunks.
- Original PDFs are excluded. Source metadata and URLs are in `data/metadata/dataset_manifest.json`.

## Chunking
- Maximum chunk length: 800 tokens.
- Target overlap: approximately 150 tokens.
- Chunks do not cross page boundaries.

## Embedding Models
| Model | Dimensions | Maximum sequence length |
|---|---:|---:|
| all-MiniLM-L6-v2 | 384 | 256 |
| BAAI/bge-base-en-v1.5 | 768 | 512 |
| intfloat/e5-base-v2 | 768 | 512 |

Embeddings are L2-normalized. Model-specific prefixes are used where required.

## Retrieval
FAISS `IndexFlatIP` performs exact inner-product search over normalized vectors, equivalent to cosine-similarity ranking. Retrieved chunks include source document and page metadata.

## Benchmark
- 50 manually annotated queries, 10 per category.
- Five categories: RAG, Information Retrieval, Large Language Models, Embedding Models, and RAG Evaluation.
- Relevance grades: 1, 2, and 3. Current annotations contain grades 2 and 3.
- Difficulty levels: easy, medium, and hard.
- Metrics: Precision@K, Recall@K, MRR@K, nDCG@K, and judged coverage@K.
- K values: 1, 3, 5, and 10.

Unannotated chunks are treated as non-relevant in conventional ranking metrics. Judged coverage is reported because not every retrieved chunk has a manual relevance judgment.

## Overall Results at K=5
| Configuration | Precision | Recall | MRR | nDCG |
|---|---:|---:|---:|---:|
| MiniLM, 256 tokens | 0.2760 | 0.4800 | 0.5890 | 0.4615 |
| BGE, 256 tokens | 0.2680 | 0.4717 | 0.6353 | 0.4873 |
| BGE, 512 tokens | 0.3160 | 0.5567 | 0.7290 | 0.5737 |
| E5, 256 tokens | 0.2800 | 0.4833 | 0.6833 | 0.4873 |
| E5, 512 tokens | 0.3080 | 0.5467 | 0.6913 | 0.5300 |

BGE at 512 tokens achieved the highest scores among the tested configurations. Results are preliminary because the benchmark is small and judged coverage is limited.

## Experiments
1. Original model configurations.
2. Controlled 256-token configurations for all three models.
3. Controlled 512-token configurations for BGE and E5.

## Repository Structure
- `src/ingestion/`: PDF ingestion, chunking, validation.
- `src/retrieval/`: embedding generation, FAISS indexing, retrieval.
- `src/evaluation/`: retrieval evaluation and experiment comparison.
- `data/evaluation/`: final annotated benchmark files.
- `data/metadata/`: paper metadata and manifest.
- `results/`: validation reports and experiment summaries.

Downloaded PDFs, extracted text, generated embeddings, FAISS binaries, and intermediate annotation material are excluded from version control.

## Installation
Python 3.12 was used for development.
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch GPU users may need to install a CUDA-compatible wheel separately, matching their driver and CUDA environment.

## Storage Configuration
Generated embeddings and FAISS indexes are stored outside the repository. Set the storage directory before running the pipeline:
```powershell
$env:RAGBENCH_STORAGE = "D:\RAGBench_Storage"
```
If unset, scripts use a `RAGBench_Storage` directory under the user home directory.

## Limitations
- The benchmark contains 50 queries and is relatively small.
- Many retrieved chunks remain unjudged.
- Model input sequence lengths affect retrieval results.
- The controlled 512-token experiment covers BGE and E5; MiniLM uses a 256-token limit.
- End-to-end answer generation, answer-quality evaluation, and a user-facing application are not implemented.

## Reproducibility
Validation reports and experiment summary CSV files are included under `results/`. Original PDFs and generated model artifacts are not committed. Users must download the source papers and regenerate processed data, embeddings, and indexes before running the complete pipeline.
