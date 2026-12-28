"""
RAG Tutorial — Build and Measure a Retrieval System from Scratch

Requirements: uv sync --group rag
Model: qwen2.5:7b via Ollama (http://localhost:11434)
Embeddings and reranker: sentence-transformers (~90 MB each, run on CPU)

No framework and no vector database. The documents describe a fictional product,
so the model cannot know the answers: whatever it gets right comes from retrieval.

    python rag_tutorial.py                                    # the tutorial
    python rag_tutorial.py --ask "How do I reset a K2?"       # one question
    python rag_tutorial.py --ask "..." --documents my_folder  # your own .md files
"""

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openai import OpenAI
from sentence_transformers import CrossEncoder, SentenceTransformer

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

TUTORIAL_DIR = Path(__file__).resolve().parents[1]
DOCUMENTS_DIR = TUTORIAL_DIR / "documents"

MODEL = "qwen2.5:7b"
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# On CPU, so that the whole GPU is left to Ollama
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")


# ---------------------------------------------------------------------------
# Test questions
# ---------------------------------------------------------------------------

# (question, document, passage that holds the answer, accepted answers)
QUESTIONS = [
    ("How do I wipe the settings on a K2?", "hardware-k2.md", "for 12 seconds", ["12 seconds"]),
    ("Can I swap a broken disk on the K4 without turning it off?", "hardware-k4.md", "hot-swappable", ["hot swappable", "while the unit is running", "yes"]),
    ("What is the biggest drive I can put in a K2?", "hardware-k2.md", "up to 18 TB", ["18 tb"]),
    ("How loud is the K4?", "hardware-k4.md", "31 decibels", ["31 decibels", "31 db"]),
    ("How much electricity does the K2 use when it is doing nothing?", "hardware-k2.md", "9 watts at idle", ["9 watts", "9 w"]),
    ("How long does the K4 need to rebuild 1 TB?", "hardware-k4.md", "100 minutes", ["100 minutes"]),
    ("What does an amber light mean?", "hardware-k2.md", "turns amber", ["needs attention"]),
    ("Which port must my firewall let through?", "installation.md", "port 8443", ["8443"]),
    ("How long is a pairing code valid?", "installation.md", "expires after 15 minutes", ["15 minutes"]),
    ("Which Windows versions can run the agent?", "installation.md", "Windows 10 and later", ["windows 10"]),
    ("How often are laptops backed up if I change nothing?", "backup-policies.md", "every four hours", ["four hours", "4 hours"]),
    ("I erased a file two months ago, can I still get it back?", "backup-policies.md", "for 90 days", ["90 days", "yes"]),
    ("How do I stop the server from ever removing an employee's data?", "backup-policies.md", "under legal hold", ["legal hold"]),
    ("What size of USB stick do I need to restore a whole computer?", "backup-policies.md", "at least 8 GB", ["8 gb"]),
    ("What does KS-207 mean?", "error-codes.md", "out of space", ["out of space", "less than 3%"]),
    ("What should I do about KS-107?", "error-codes.md", "The pairing code was rejected", ["new one", "new code", "new pairing code"]),
    ("I keep getting KS-315, is it serious?", "error-codes.md", "more than three times in a month", ["three times", "faulty memory"]),
    ("What happens with KS-402?", "error-codes.md", "could not be checked for 14 days", ["licence", "license"]),
    ("How much does the Studio plan cost?", "plans-and-billing.md", "| Studio | 29 euros", ["29 euros", "€29", "29€"]),
    ("What happens if my card keeps being declined?", "plans-and-billing.md", "the account becomes read-only", ["read only"]),
    ("Do schools pay less?", "plans-and-billing.md", "schools get 40% off", ["40%"]),
    ("How long do I have to send a server back for a refund?", "plans-and-billing.md", "within 45 days of delivery", ["45 days"]),
    ("Can you recover my files if I forget my passphrase?", "security.md", "24 words", ["recovery sheet", "cannot", "no"]),
    ("In which cities is the off-site copy stored?", "security.md", "Helsinki and Lyon", ["helsinki"]),
    ("Can I get my login code by SMS?", "security.md", "Text messages are not supported", ["not supported", "no"]),
    ("What is the maximum number of API calls?", "api.md", "120 requests per minute", ["120 requests"]),
    ("What does the X-Kestrel-Token header contain?", "api.md", "`X-Kestrel-Token` header", ["token"]),
    ("How long did the server keep deleted files before version 5.0?", "release-notes.md", "Previously they were kept for 60 days", ["60 days"]),
    ("Until when will the K1 get security fixes?", "release-notes.md", "until December 2027", ["december 2027"]),
    ("How long is the K4 under warranty?", "support.md", "the K4 for five years", ["five years", "five year", "5 years"]),
]

# Plausible questions that the documents do not answer
UNANSWERABLE = [
    "How much does the Kestrel K2 cost to buy?",
    "What processor is inside the K4?",
    "Is there a mobile app for iPhone?",
    "Can the K4 use SSD drives?",
    "Who founded the company behind Kestrel?",
    "Can I back up a Google Workspace account?",
    "What does error KS-500 mean?",
    "How much does the Enterprise plan cost?",
    "What is the phone number of the support team?",
    "Does the agent run on FreeBSD?",
]


# ---------------------------------------------------------------------------
# Helpers: documents and chunks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    source: str  # file the text comes from
    text: str    # what is indexed and shown to the model


def load_documents(folder=DOCUMENTS_DIR):
    """Read every Markdown file of a folder into {name: text}."""
    documents = {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.md"))}
    if not documents:
        raise SystemExit(f"No .md file in {folder}")
    return documents


def chunk_fixed(documents, size=500, overlap=100):
    """Cut every `size` characters, wherever that falls."""
    return [
        Chunk(source, text[start:start + size])
        for source, text in documents.items()
        for start in range(0, max(len(text) - overlap, 1), size - overlap)
    ]


def chunk_by_heading(documents, max_chars=900, with_title=True):
    """One chunk per section, optionally starting with "Document title > Section"."""
    chunks = []
    for source, text in documents.items():
        title = re.search(r"^# (.+)", text, re.MULTILINE)
        title = title.group(1) if title else source
        body = re.sub(r"\A\s*# .+\n", "", text)
        for section in re.split(r"^(?=## )", body, flags=re.MULTILINE):
            heading = re.match(r"## (.+)\n", section)
            content = section[heading.end():].strip() if heading else section.strip()
            if not content:
                continue
            prefix = title if with_title else ""
            if heading:
                prefix += (" > " if prefix else "") + heading.group(1)
            # A long section is split between paragraphs, and each part keeps the prefix
            part = ""
            for paragraph in content.split("\n\n"):
                if part and len(part) + len(paragraph) > max_chars:
                    chunks.append(Chunk(source, f"{prefix}\n{part}".strip()))
                    part = ""
                part += ("\n\n" if part else "") + paragraph
            chunks.append(Chunk(source, f"{prefix}\n{part}".strip()))
    return chunks


# ---------------------------------------------------------------------------
# Helpers: search
# ---------------------------------------------------------------------------


def tokenize(text):
    """Lowercase words. Codes such as KS-207 stay in one piece."""
    return re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())


class Index:
    """Searches a list of chunks. Every method returns chunk positions, best first."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.vectors = embedder.encode([c.text for c in chunks], normalize_embeddings=True)
        self.words = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(words.values()) for words in self.words]
        self.document_frequency = Counter(word for words in self.words for word in words)

    def dense(self, query):
        """Rank by meaning: cosine similarity between embeddings."""
        scores = self.vectors @ embedder.encode(query, normalize_embeddings=True)
        return np.argsort(-scores).tolist()

    def keyword(self, query, k1=1.5, b=0.75):
        """Rank by shared words, with BM25. Chunks that share no word are left out."""
        average = sum(self.lengths) / len(self.lengths)
        scores = {}
        for i, words in enumerate(self.words):
            for word in set(tokenize(query)) & words.keys():
                df = self.document_frequency[word]
                rarity = math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))
                length = 1 - b + b * self.lengths[i] / average
                tf = words[word] * (k1 + 1) / (words[word] + k1 * length)
                scores[i] = scores.get(i, 0) + rarity * tf
        return sorted(scores, key=scores.get, reverse=True)

    def hybrid(self, query, depth=20):
        """Merge both rankings with reciprocal rank fusion: only positions count."""
        scores = Counter()
        for ranking in (self.dense(query), self.keyword(query)):
            for position, i in enumerate(ranking[:depth]):
                scores[i] += 1 / (60 + position)
        return [i for i, _ in scores.most_common()]

    def reranked(self, query, depth=20):
        """Let a cross-encoder read the question next to each of the best hybrid results."""
        candidates = self.hybrid(query, depth)[:depth]
        scores = reranker.predict([(query, self.chunks[i].text) for i in candidates])
        return [candidates[j] for j in np.argsort(-scores)]

    def search(self, query, method="reranked", k=4):
        """Return the k best chunks for a method: dense, keyword, hybrid or reranked."""
        return [self.chunks[i] for i in getattr(self, method)(query)[:k]]


# ---------------------------------------------------------------------------
# Helpers: generation
# ---------------------------------------------------------------------------

REFUSAL = "I don't know based on the documents."

BASIC_PROMPT = "Answer the question in one or two sentences, using the numbered passages."

STRICT_PROMPT = f"""Answer the question in one or two sentences, using only the numbered passages.
After each statement, cite the number of the passage it comes from, in square brackets.
If the passages do not contain the answer, reply exactly: {REFUSAL}
Related information is not an answer. Never guess."""


def chat(system, user):
    """One deterministic call to the local model."""
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        seed=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return response.choices[0].message.content.strip()


def format_passages(chunks):
    """Number the chunks so the model can cite them."""
    return "\n\n".join(f"[{n}] ({c.source}) {c.text}" for n, c in enumerate(chunks, start=1))


def ask(index, question, method="reranked", k=4, system=STRICT_PROMPT):
    """The whole system: retrieve, then generate. Returns the answer and its passages."""
    passages = index.search(question, method, k)
    return chat(system, f"{format_passages(passages)}\n\nQuestion: {question}"), passages


def cited_sources(answer, passages):
    """Map [n] citations to files, and report the numbers that match no passage."""
    numbers = sorted({int(n) for group in re.findall(r"\[([\d,\s]+)\]", answer) for n in re.findall(r"\d+", group)})
    valid = [n for n in numbers if 1 <= n <= len(passages)]
    return [passages[n - 1].source for n in valid], [n for n in numbers if n not in valid]


# ---------------------------------------------------------------------------
# Helpers: evaluation
# ---------------------------------------------------------------------------


def evaluate_retrieval(index, method):
    """Score a search method on the test questions, without calling the LLM."""
    ranks = []
    for question, source, evidence, _ in QUESTIONS:
        results = [index.chunks[i] for i in getattr(index, method)(question)]
        found = [n for n, c in enumerate(results, 1) if c.source == source and evidence in c.text]
        ranks.append(found[0] if found else math.inf)
    return {
        "hit@1": sum(r <= 1 for r in ranks) / len(ranks),
        "hit@4": sum(r <= 4 for r in ranks) / len(ranks),
        "mrr": sum(1 / r for r in ranks) / len(ranks),
        "missed": [q[0] for q, r in zip(QUESTIONS, ranks) if r > 4],
    }


def is_correct(answer, accepted):
    """True if the answer contains one of the accepted strings as whole words."""
    answer = answer.lower().replace("-", " ")
    return any(re.search(rf"(?<!\w){re.escape(a)}(?!\w)", answer) for a in accepted)


def evaluate_answers(index, method, system):
    """Run the whole system on the test questions. Returns one row per question."""
    rows = []
    for question, source, _, accepted in QUESTIONS:
        answer, passages = ask(index, question, method, system=system)
        rows.append({
            "question": question,
            "answer": answer,
            "correct": is_correct(answer, accepted),
            "cited": source in cited_sources(answer, passages)[0],
        })
    return rows


def show_results(chunks):
    for n, chunk in enumerate(chunks, 1):
        print(f"  {n}. [{chunk.source}] {' '.join(chunk.text.split())[:85]}")


# ---------------------------------------------------------------------------
# 1. Asking Without Documents
# ---------------------------------------------------------------------------


def demo_asking_without_documents():
    print("=== 1. Asking Without Documents ===\n")

    # The model has never seen this product
    for question in ("How do I wipe the settings on a Kestrel K2 backup server?", "What does Kestrel error KS-207 mean?"):
        print(f"Q: {question}")
        print(f"A: {chat('Answer in one or two sentences.', question)}\n")


# ---------------------------------------------------------------------------
# 2. Cutting Documents into Chunks
# ---------------------------------------------------------------------------


def demo_cutting_documents_into_chunks():
    print("=== 2. Cutting Documents into Chunks ===\n")

    documents = load_documents()
    print(f"{len(documents)} documents, {sum(len(t.split()) for t in documents.values())} words\n")

    # Fixed size: simple, but blind to the structure
    fixed = chunk_fixed(documents)
    print(f"--- Fixed size: {len(fixed)} chunks. The second one: ---\n{fixed[1].text}\n")

    # One chunk per section, with the document title in front
    sections = chunk_by_heading(documents)
    print(f"--- By heading: {len(sections)} chunks. The second one: ---\n{sections[1].text}\n")

    # The embedding model ignores everything after its limit, without a warning
    def tokens(text):
        return len(embedder.tokenizer(text, verbose=False)["input_ids"])

    print(f"Embedding model limit: {embedder.max_seq_length} tokens")
    print(f"Longest document: {max(tokens(t) for t in documents.values())} tokens")
    print(f"Longest section:  {max(tokens(c.text) for c in sections)} tokens\n")


# ---------------------------------------------------------------------------
# 3. Searching by Meaning
# ---------------------------------------------------------------------------


def demo_searching_by_meaning():
    print("=== 3. Searching by Meaning ===\n")

    index = Index(chunk_by_heading(load_documents()))
    print(f"Index: {index.vectors.shape[0]} chunks x {index.vectors.shape[1]} dimensions\n")

    # The words differ ("erased" / "deleted"), the meaning is the same
    for question in ("I erased a file two months ago, can I still get it back?", "What does KS-207 mean?"):
        print(f"Q: {question}")
        show_results(index.search(question, "dense", k=3))
        print()


# ---------------------------------------------------------------------------
# 4. Searching by Keyword
# ---------------------------------------------------------------------------


def demo_searching_by_keyword():
    print("=== 4. Searching by Keyword ===\n")

    index = Index(chunk_by_heading(load_documents()))

    # Same two questions as in section 3
    for question in ("I erased a file two months ago, can I still get it back?", "What does KS-207 mean?"):
        print(f"Q: {question}")
        show_results(index.search(question, "keyword", k=3))
        print()


# ---------------------------------------------------------------------------
# 5. Combining and Reranking
# ---------------------------------------------------------------------------


def demo_combining_and_reranking():
    print("=== 5. Combining and Reranking ===\n")

    index = Index(chunk_by_heading(load_documents()))
    question = "How do I stop the server from ever removing an employee's data?"
    print(f"Q: {question}")
    for method in ("dense", "keyword", "hybrid", "reranked"):
        print(f"{method}:")
        show_results(index.search(question, method, k=3))
    print()


# ---------------------------------------------------------------------------
# 6. Measuring Retrieval
# ---------------------------------------------------------------------------


def demo_measuring_retrieval():
    print("=== 6. Measuring Retrieval ===\n")

    documents = load_documents()
    chunkings = {
        "fixed size": chunk_fixed(documents),
        "heading, no title": chunk_by_heading(documents, with_title=False),
        "heading + title": chunk_by_heading(documents),
    }
    print(f"{'chunks':<20}{'search':<11}{'hit@1':<8}{'hit@4':<8}MRR")
    for name, chunks in chunkings.items():
        index = Index(chunks)
        for method in ("dense", "keyword", "hybrid", "reranked"):
            r = evaluate_retrieval(index, method)
            print(f"{name:<20}{method:<11}{r['hit@1']:<8.0%}{r['hit@4']:<8.0%}{r['mrr']:.2f}")

    print("\nStill missed in the top 4 by the last row:")
    for question in r["missed"] or ["none"]:
        print(f"  {question}")
    print()


# ---------------------------------------------------------------------------
# 7. Answering with Citations
# ---------------------------------------------------------------------------


def demo_answering_with_citations():
    print("=== 7. Answering with Citations ===\n")

    index = Index(chunk_by_heading(load_documents()))
    for question in (
        "How do I wipe the settings on a K2?",
        "How long did the server keep deleted files before version 5.0?",
        "What does error KS-500 mean?",
    ):
        answer, passages = ask(index, question)
        sources, invalid = cited_sources(answer, passages)
        print(f"Q: {question}\nA: {answer}")
        print(f"   sources: {sources or 'none'}{f', invalid citations: {invalid}' if invalid else ''}\n")


# ---------------------------------------------------------------------------
# 8. Measuring the Whole System
# ---------------------------------------------------------------------------


def demo_measuring_the_whole_system():
    print("=== 8. Measuring the Whole System ===\n")

    documents = load_documents()
    weak = Index(chunk_fixed(documents))
    strong = Index(chunk_by_heading(documents))

    # Questions the documents answer: right value, and right document cited?
    print(f"{'retrieval':<24}{'prompt':<9}{'correct':<10}right document cited")
    correct = sum(is_correct(chat("Answer in one or two sentences.", q), ok) for q, _, _, ok in QUESTIONS)
    print(f"{'none':<24}{'-':<9}{f'{correct}/{len(QUESTIONS)}':<10}-")
    for name, index, method, prompt, system in (
        ("fixed size + keyword", weak, "keyword", "strict", STRICT_PROMPT),
        ("heading + reranked", strong, "reranked", "basic", BASIC_PROMPT),
        ("heading + reranked", strong, "reranked", "strict", STRICT_PROMPT),
    ):
        rows = evaluate_answers(index, method, system)
        correct, cited = (sum(row[key] for row in rows) for key in ("correct", "cited"))
        print(f"{name:<24}{prompt:<9}{f'{correct}/{len(rows)}':<10}"
              + (f"{cited}/{len(rows)}" if system == STRICT_PROMPT else "- (not asked to cite)"))

    print("\nWrong in the last row:")
    for row in rows:
        if not row["correct"]:
            print(f"  Q: {row['question']}\n  A: {row['answer']}")

    # Questions they do not answer: read what comes back
    for name, system in (("basic", BASIC_PROMPT), ("strict", STRICT_PROMPT)):
        print(f"\nQuestions without an answer, {name} prompt:")
        for question in UNANSWERABLE:
            print(f"  Q: {question}\n  A: {ask(strong, question, system=system)[0]}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    demo_asking_without_documents()
    demo_cutting_documents_into_chunks()
    demo_searching_by_meaning()
    demo_searching_by_keyword()
    demo_combining_and_reranking()
    demo_measuring_retrieval()
    demo_answering_with_citations()
    demo_measuring_the_whole_system()
    print("All demos completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG tutorial")
    parser.add_argument("--ask", metavar="QUESTION", help="answer one question instead of running the tutorial")
    parser.add_argument("--documents", default=DOCUMENTS_DIR, help="folder of .md files to search")
    args = parser.parse_args()
    if args.ask:
        reply, used = ask(Index(chunk_by_heading(load_documents(args.documents))), args.ask)
        print(f"{reply}\nSources: {', '.join(dict.fromkeys(cited_sources(reply, used)[0])) or 'none'}")
    else:
        main()
