# RAG — Build and Measure a Retrieval System from Scratch

**Retrieval-augmented generation** answers questions from your own documents: a search step picks a few passages, and the model writes the answer from them. This tutorial builds every part in plain Python, with a local Qwen2.5-7B, and measures each choice.

The [LangChain tutorial](../langchain/README.md) has a shorter version built from ready-made parts. Start here to understand what those parts do.

## What we measured

30 questions on ten pages about a fictional product, so the model cannot know the answers.

**Search alone**: how often the right passage comes first (hit@1) or in the first four (hit@4).

| Chunks | Search | hit@1 | hit@4 |
|---|---|---|---|
| Fixed size | keyword (BM25) | 53% | 87% |
| Fixed size | dense (embeddings) | 57% | 90% |
| By heading + title | keyword | 60% | 83% |
| By heading + title | dense | 83% | 93% |
| By heading + title | hybrid | 83% | 97% |
| By heading + title | **hybrid + reranking** | **97%** | **100%** |

**Whole system**: search, then answer.

| Retrieval | Prompt | Correct answers | Right document cited |
|---|---|---|---|
| None | - | 3/30 | - |
| Fixed size + keyword | strict | 25/30 | 21/30 |
| By heading + reranking | basic | 30/30 | not asked to cite |
| By heading + reranking | **strict** | 29/30 | 29/30 |

- **Better search gives better answers**, with the same model and the same prompt.
- **The strict prompt costs one answer.** In return, every answer cites its source, and all ten questions the documents do not cover get the same refusal sentence, which code can detect.
- **The scale is small.** One question is worth 3 points, and 59 chunks are easy to search. Expect lower scores on a large collection, and measure on your own questions.

## Contents

| Path | What it is |
|---|---|
| [`notebooks/rag-tutorial.ipynb`](notebooks/rag-tutorial.ipynb) | The tutorial, 8 sections, runs top-to-bottom |
| [`scripts/rag_tutorial.py`](scripts/rag_tutorial.py) | Same content as `demo_*()` functions, `main()` runs them in order |
| [`documents/`](documents/) | The ten pages. The product, the company and every number are invented |

## How to run

```bash
ollama pull qwen2.5:7b               # once
uv sync --group rag

uv run python inference/rag/scripts/rag_tutorial.py
uv run jupyter lab                   # or the notebook
```

The first run downloads the embedding model and the reranker (~90 MB each). A full run takes about 2 minutes on an RTX 2070 Super.

To use the system on its own, with the tutorial's documents or your own Markdown files:

```bash
uv run python inference/rag/scripts/rag_tutorial.py --ask "How do I reset a K2?"
uv run python inference/rag/scripts/rag_tutorial.py --ask "..." --documents path/to/folder
```

## Sections

1. **Asking Without Documents** — the model invents an answer
2. **Cutting Documents into Chunks** — fixed size or by heading, and the 256-token trap
3. **Searching by Meaning** — embeddings find synonyms and confuse error codes
4. **Searching by Keyword** — BM25 does the opposite
5. **Combining and Reranking** — reciprocal rank fusion, then a cross-encoder
6. **Measuring Retrieval** — 3 ways to chunk × 4 ways to search
7. **Answering with Citations** — the prompt, and checking the citations in code
8. **Measuring the Whole System** — answers, citations and refusals

## Good to know

- **Embeddings are cut at 256 tokens, silently.** `chunk_by_heading()` splits long sections between paragraphs, but a single very long paragraph or table stays whole, and its end is not searchable by meaning.
- **English only.** Both small models were trained on English. For French documents, switch to multilingual ones.
- **The index is rebuilt at each start.** That is instant for ten pages. For thousands, save the vectors, and use a vector database once you need updates or filters.
- **Documents go straight into the prompt.** A page that contains instructions can influence the answer, so only index sources you trust.

## When not to use RAG

| Your situation | Use |
|---|---|
| All the documents fit in the context window | Put them in the prompt |
| You want a new behaviour or style, not new facts | [Fine-tuning](../../fine-tuning/README.md) |
| The answer is a total or a filter over records | A database query |
