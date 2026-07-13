# Interview Preparation: LLM Prompting Strategies for Financial Document Extraction

This document is designed to help you explain and defend the project in an AI/LLM Research Engineer interview. The goal is not to sound like you wrote an academic paper. The goal is to sound like you understand the problem, the engineering decisions, the tradeoffs, the results, and the limitations well enough to work on applied LLM systems at a startup.

The project you should describe is an end-to-end benchmark of Zero-Shot prompting, Chain-of-Thought prompting, and Retrieval-Augmented Generation for extracting structured financial information from quarterly financial filings and earnings transcripts. In your actual implementation, the corpus focused on Britannia and Dabur, two Indian FMCG companies, across 8 quarters. The pipeline processed 32 documents, produced 1,501 chunks, generated 384-dimensional embeddings using `all-MiniLM-L6-v2`, indexed them with FAISS, stored metadata in SQLite, retrieved top-k context chunks, and used LLaMA 3.3 70B through Groq for extraction.

The most important interview story is this: full-document prompting works as a baseline, but it is expensive, slow, and brittle on long financial documents. RAG worked better because it narrowed the model's attention to the most relevant document chunks, reduced input tokens, reduced latency, reduced cost, and gave the model more grounded evidence for each extraction.

## Section 1: 30-Second Interview Answer

If an interviewer says, "Tell me about this project," a strong 30-second answer would be:

"I built an end-to-end LLM research pipeline for extracting structured financial metrics from quarterly filings and earnings transcripts. I compared three approaches: Zero-Shot prompting, Chain-of-Thought prompting, and Retrieval-Augmented Generation. The RAG pipeline used Sentence Transformers to embed 1,501 financial document chunks, FAISS for vector search, SQLite for metadata filtering, and LLaMA 3.3 70B through Groq for extraction. The core problem was that financial documents are long and repetitive, so full-document prompting wastes tokens and naive vector search can retrieve the wrong quarter or company. I solved that with document-aware retrieval, where SQLite first filters by company, quarter, year, and document type, and FAISS then ranks the relevant chunks semantically. Compared with Zero-Shot prompting, the RAG approach used about 79% fewer tokens, reduced latency by about 74%, and was roughly 9.6 times cheaper, while also producing the strongest extraction quality among the approaches I benchmarked."

If you have more time, you can add one sentence:

"The main technical lesson was that for homogeneous enterprise documents, RAG is not just about semantic search; metadata filtering is essential because many documents share almost identical language."

## Section 2: Problem Statement

The business problem was to automate the extraction of key financial metrics and management commentary from long, semi-structured financial documents. In a real analyst workflow, someone may need to read quarterly filings, earnings call transcripts, investor presentations, or annual reports and pull out numbers such as revenue, net profit, EPS, margins, assets, liabilities, or segment-level business metrics. This is repetitive work, but it is also high-stakes because small extraction errors can affect valuation models, investment decisions, dashboards, and downstream analysis.

Financial document extraction is difficult because financial documents combine structured, semi-structured, and unstructured information. A quarterly filing may contain tables, footnotes, regulatory boilerplate, standalone and consolidated statements, repeated metric names, and values across multiple periods. An earnings transcript may contain management commentary, analyst questions, forward-looking statements, and qualitative explanations. The same metric can appear in multiple places with slightly different wording. For example, "revenue from operations," "net sales," and "total operating revenue" may refer to similar concepts, while "profit before tax," "profit after tax," and "net profit for the period" are related but not interchangeable.

Another challenge is that financial documents are repetitive across companies and quarters. Every quarterly filing uses phrases like "revenue from operations," "profit after tax," "basic earnings per share," and "total income." Because the wording is so similar, a naive retrieval system can easily retrieve a semantically similar chunk from the wrong company or wrong quarter. This is especially risky in finance because the language around a metric may be almost identical even when the number is different.

LLMs struggle with long financial documents for three main reasons. First, context windows are limited, and even when a model technically supports a long context window, performance can degrade when the prompt contains too much irrelevant information. Second, long prompts increase cost and latency because every input token must be processed by the model. Third, the model may focus on the wrong part of the document, confuse similar tables, or produce plausible-looking values that are not actually grounded in the source text. In this project, that is why RAG was useful: instead of asking the model to read the entire document, the pipeline retrieved the small set of chunks most likely to contain the answer.

The project therefore answered a practical question: for financial extraction, is it better to send the whole document to a strong LLM, ask the LLM to reason step by step, or retrieve targeted context first and then ask the LLM to extract? The results favored RAG from an applied systems perspective because it gave the best efficiency profile and the most defensible accuracy story.

## Section 3: Complete Architecture

At a high level, the system starts with financial documents, cleans and chunks them, converts each chunk into an embedding, stores vectors in FAISS and metadata in SQLite, retrieves relevant chunks for a query, builds a prompt, calls LLaMA 3.3 70B, and writes structured extraction outputs that can be evaluated against ground truth.

The core RAG path can be explained simply as: Documents go into chunking, chunking produces smaller text units, embedding generation converts those chunks into vectors, FAISS stores and searches those vectors, retrieval selects the most relevant chunks, prompt construction inserts those chunks into the LLM prompt, the LLM extracts the answer, and the output is returned as structured JSON.

```mermaid
flowchart LR
    documents["Financial Documents"] --> preprocessing["Text Cleaning"]
    preprocessing --> chunking["Chunking"]
    chunking --> embeddings["Embedding Generation"]
    embeddings --> faiss["FAISS Vector Index"]
    chunking --> sqlite["SQLite Metadata Store"]
    faiss --> retrieval["Retrieval"]
    sqlite --> retrieval
    retrieval --> promptConstruction["Prompt Construction"]
    promptConstruction --> llm["LLaMA 3.3 70B"]
    llm --> output["Structured JSON Output"]
```

The detailed architecture is slightly more nuanced because the project benchmarked three methods. Zero-Shot and Chain-of-Thought used cleaned document text directly, while RAG used the chunking, embedding, FAISS, and SQLite retrieval path before constructing the final prompt.

```mermaid
flowchart TD
    rawDocs["Raw PDFs"] --> cleaner["text_cleaning.py"]
    cleaner --> cleanedJson["Cleaned JSON Documents"]

    cleanedJson --> zeroShotPrompt["Zero-Shot Prompt"]
    cleanedJson --> cotPrompt["Chain-of-Thought Prompt"]

    cleanedJson --> chunker["chunking.py"]
    chunker --> chunks["1,501 Chunks"]
    chunks --> sentenceTransformer["all-MiniLM-L6-v2"]
    sentenceTransformer --> vectors["384-Dim Normalized Vectors"]
    vectors --> faissIndex["FAISS IndexFlatIP"]
    chunks --> metadataDb["SQLite Metadata Sidecar"]

    userQuery["Metric Extraction Query"] --> ragRetriever["Document-Aware RAG Retriever"]
    faissIndex --> ragRetriever
    metadataDb --> ragRetriever
    ragRetriever --> topKContexts["Top-5 Retrieved Contexts"]
    topKContexts --> ragPrompt["RAG Prompt With Context Citations"]

    zeroShotPrompt --> groqLLM["Groq LLaMA 3.3 70B"]
    cotPrompt --> groqLLM
    ragPrompt --> groqLLM

    groqLLM --> predictions["Predicted Metrics And Commentary"]
    groundTruth["Ground Truth JSON Files"] --> evaluator["Unified Evaluator"]
    predictions --> evaluator
    evaluator --> reports["JSON CSV HTML Reports"]
```

The end-to-end data flow begins with raw financial PDFs and transcript PDFs. The preprocessing layer extracts text, normalizes currency symbols, removes boilerplate, cleans page numbers, normalizes whitespace, and handles transcript-specific formatting such as speaker labels and timestamps. The output of this step is a set of cleaned JSON documents with metadata such as company, quarter, year, and document type.

The cleaned text is then chunked. The primary strategy in the project was fixed-size chunking with a chunk size of 1,000 and overlap of 200. The overlap matters because financial values often appear near headings or table boundaries, and without overlap a metric label and its value could be split across two chunks. Each chunk receives metadata such as chunk ID, document ID, company, quarter, year, document type, section type, and whether it appears to contain financial data.

After chunking, each chunk is passed through the Sentence Transformer model `all-MiniLM-L6-v2`, which produces a 384-dimensional embedding. The embeddings are normalized, which allows inner product similarity in FAISS to behave like cosine similarity. The vectors are stored in FAISS using `IndexFlatIP`, while the metadata is stored separately in SQLite. This dual-layer design is important because FAISS is excellent for vector similarity search but not designed to handle rich structured metadata filtering by itself.

At query time, the RAG system receives a query such as "Extract revenue, net profit, EPS, and margins for Britannia Q1 FY2024." The system embeds the query, uses SQLite to select only the chunks belonging to the correct company, quarter, year, and document type, reconstructs the corresponding vectors from FAISS, scores those vectors against the query embedding, and returns the top-k most relevant chunks. Those chunks are inserted into a RAG prompt that instructs the LLM to use only the retrieved context and produce structured JSON with citations or confidence fields.

The LLM output is then evaluated against manually prepared ground truth. For financial numbers, the evaluator computes exact match with tolerance, F1, and MAPE. For transcript commentary, it computes text similarity, ROUGE-L, and BLEU. Efficiency metrics such as token usage, latency, and cost are tracked across methods, which allows the project to compare not only accuracy but also cost and speed.

The most important architectural decision was separating vector similarity from metadata constraints. In a simpler RAG demo, one might run global semantic search over all chunks. In this project, that would be dangerous because all financial reports contain similar vocabulary. By filtering by document metadata first and ranking semantically second, the retrieval layer becomes much more reliable.

## Section 4: Component Deep Dive

### RAG

Retrieval-Augmented Generation is an architecture where the system retrieves relevant external context before asking the language model to generate an answer. Instead of relying only on what the model already knows or sending the entire document into the prompt, RAG gives the model a focused set of evidence. In this project, RAG retrieved the top 5 chunks from the relevant financial document and then asked LLaMA 3.3 70B to extract metrics from those chunks.

RAG was chosen because financial documents are long, repetitive, and expensive to pass wholesale into an LLM. The retrieval step reduces the amount of text sent to the model and increases the chance that the prompt contains the exact table or commentary needed for extraction. It also makes the answer more defensible because the output can be tied back to retrieved contexts.

The main alternatives were Zero-Shot full-document prompting, Chain-of-Thought full-document prompting, fine-tuning, and classical rule-based extraction. Zero-Shot is simple but expensive and less focused. Chain-of-Thought can improve reasoning but increases token usage and does not solve the long-context problem by itself. Fine-tuning could teach the model output format and domain patterns, but it would not automatically give the model access to new quarterly documents unless retrieval or another grounding mechanism was added. Rule-based extraction is fast and deterministic but brittle across formatting changes.

The tradeoff with RAG is that the system becomes dependent on retrieval quality. If the relevant chunk is not retrieved, the LLM may not have enough evidence to answer correctly. RAG also introduces extra engineering complexity: chunking, embedding, indexing, metadata management, and retrieval evaluation. In this project, that complexity was justified because it gave major reductions in tokens, latency, and cost.

### LLaMA 3.3 70B

LLaMA 3.3 70B is a large open-weight language model with strong general reasoning and instruction-following capability. In this project, it was accessed through Groq using the `llama-3.3-70b-versatile` model. The model handled the final extraction step: given either a full document or retrieved context chunks, it generated structured financial metrics and commentary.

It was chosen because it offered a good balance between capability, speed, and cost. A 70B model is strong enough to follow structured extraction instructions and handle financial language, while Groq provides fast inference and relatively low cost. This made it practical to run repeated benchmarks across Zero-Shot, Chain-of-Thought, and RAG without the cost becoming prohibitive.

Alternatives include GPT-4-class models, Claude, Gemini, smaller open models such as LLaMA 8B, or local inference with quantized models. GPT-4-class systems may be more accurate in some cases, but they are often more expensive. Smaller models may be cheaper, but they may struggle with long prompts, financial nuance, and reliable JSON output. Local inference gives control and privacy but requires GPU infrastructure and more operational work.

The tradeoff is that even a strong LLM is not guaranteed to be faithful. It can still hallucinate, confuse similar values, or produce malformed output. That is why the project did not rely only on model quality. It combined the model with retrieval, structured prompts, low temperature, and evaluation metrics.

### FAISS

FAISS is a library from Meta for efficient vector similarity search. It stores numerical embeddings and allows the system to quickly find vectors that are closest to a query vector. In this project, FAISS stored the 384-dimensional chunk embeddings and supported semantic retrieval over the financial document corpus.

FAISS was chosen because it is fast, local, lightweight, and well suited for research-scale vector search. The corpus had 1,501 chunks, so a simple flat index was enough. The project used `IndexFlatIP`, which performs exact inner-product search. Because the embeddings were L2-normalized, inner product was equivalent to cosine similarity.

Alternatives include Chroma, Pinecone, Weaviate, Milvus, Elasticsearch with vector search, or pgvector. Managed vector databases are useful when scaling to production with distributed storage, filtering, dashboards, and operational support. For this project, FAISS was a strong choice because it avoided external infrastructure and gave transparent control over indexing and retrieval.

The tradeoff is that FAISS by itself is not a full database. It does not naturally manage rich metadata, document permissions, versioning, or complex filters. That is why the project paired FAISS with SQLite. FAISS handled vector ranking, while SQLite handled metadata constraints such as company, quarter, year, and document type.

### SQLite

SQLite is an embedded relational database. In this project, SQLite acted as a metadata sidecar for the FAISS vector index. Each chunk had metadata such as company, quarter, year, document type, and chunk ID, and SQLite allowed the system to filter candidate chunks before vector ranking.

SQLite was chosen because the project needed reliable metadata filtering without setting up a separate database server. It is simple, local, durable, and works well at this scale. The important design idea was that metadata filtering should happen before semantic ranking, because the corpus contains many semantically similar financial chunks across different documents.

Alternatives include PostgreSQL, DuckDB, Elasticsearch, Chroma metadata filters, Pinecone metadata filters, or storing metadata in JSON files. PostgreSQL would be better for multi-user production systems. A managed vector database could combine vector search and metadata filtering in one service. JSON files would be simpler but less robust for structured filtering and retrieval logic.

The tradeoff is that SQLite is not designed for large distributed workloads or high-concurrency production systems. For an interview, the best way to defend this decision is to say that SQLite was appropriate for a local research pipeline and that, at production scale, you would move metadata and permissions into PostgreSQL or a managed retrieval platform.

### Sentence Transformers

Sentence Transformers is a framework for generating dense vector embeddings from text. It maps sentences, paragraphs, or chunks into a vector space where semantically similar text tends to be close together. In this project, `all-MiniLM-L6-v2` produced 384-dimensional embeddings for each chunk.

This model was chosen because it is fast, lightweight, easy to run on CPU, and good enough for semantic similarity over short-to-medium chunks. It allowed the project to embed 1,501 chunks without requiring GPU infrastructure. The 384-dimensional embedding size also kept storage and retrieval efficient.

Alternatives include `all-mpnet-base-v2`, OpenAI embeddings, Cohere embeddings, BGE embeddings, E5 embeddings, domain-specific financial embeddings, or fine-tuned embedding models. Larger embedding models may improve retrieval quality but increase compute cost and latency. API-based embeddings may perform well but add external cost and dependency. Domain-specific embeddings might help with financial language but require careful evaluation.

The tradeoff is that a general-purpose embedding model may not perfectly understand financial table structure, metric distinctions, or company-specific terminology. That is one reason the project used metadata filtering as a guardrail. Semantic similarity alone was not enough.

### Embeddings

Embeddings are numerical representations of text. They convert words, sentences, or chunks into vectors so that similarity can be computed mathematically. In the project, each document chunk became a 384-dimensional vector. A query was also embedded into the same vector space, and retrieval compared the query vector against chunk vectors.

Embeddings were chosen because keyword search alone is too brittle for financial documents. A user may ask for "net income," while the filing may say "profit after tax" or "net profit for the period." Embeddings help retrieve conceptually related text even when the exact words differ.

Alternatives include keyword search, BM25, regex extraction, table parsers, or hybrid search. Keyword search is strong for exact terms and numbers but weak with synonyms. Regex can be precise for known patterns but brittle when formatting changes. Hybrid search, which combines BM25 and embeddings, is often a strong production choice.

The tradeoff is that embeddings can blur important distinctions. "Revenue from operations for Q1 FY2024" and "Revenue from operations for Q2 FY2025" may be very close semantically even though they refer to different facts. That is why embeddings should be combined with metadata filters in financial RAG systems.

### Vector Search

Vector search is the process of finding stored vectors that are closest to a query vector. In this project, vector search was used to retrieve chunks whose meanings were closest to the extraction query. The query and chunks were embedded using the same Sentence Transformer model, and FAISS ranked chunks by similarity.

Vector search was chosen because it enables semantic retrieval. It can find relevant context even when the query wording does not exactly match the source document. This is useful for financial extraction because metric names can vary across companies and reports.

Alternatives include full-text search, SQL queries, BM25, or manually engineered section extraction. These alternatives can work well when the format is stable, but they are less flexible when wording varies. A strong production architecture might combine vector search with keyword search and structured filters.

The tradeoff is that vector search is approximate in meaning, not factual verification. It can retrieve text that sounds related but belongs to the wrong entity or time period. The project addressed that by filtering candidate chunks through SQLite metadata before scoring them semantically.

### Similarity Search

Similarity search is the specific retrieval operation where the system compares the query embedding with chunk embeddings and returns the most similar chunks. With normalized embeddings, cosine similarity measures how aligned two vectors are in direction. In this project, FAISS used inner product over normalized vectors, which behaves like cosine similarity.

Cosine similarity was chosen because for text embeddings, direction is usually more meaningful than raw vector magnitude. If vectors are normalized, cosine similarity focuses on semantic orientation rather than length. That is appropriate when comparing a query like "extract net profit and EPS" with chunks that may contain similar financial concepts in different amounts of text.

Alternatives include Euclidean distance, dot product without normalization, Manhattan distance, or learned rerankers. Euclidean distance can work, but it may be more sensitive to vector magnitude. Dot product without normalization can overweight vectors with larger norms. Cross-encoder reranking can improve precision but adds latency because it scores query-document pairs more expensively.

The tradeoff is that similarity search retrieves likely relevant text, not guaranteed correct answers. In finance, similar does not always mean correct. A semantically similar chunk from another quarter may be dangerous, which is why retrieval must include metadata constraints and evaluation.

### Chunking

Chunking is the process of splitting long documents into smaller pieces before embedding and retrieval. The project implemented multiple chunking strategies, with fixed-size chunking as the primary approach. The chosen configuration used chunks of 1,000 with overlap of 200, while also trying to preserve word boundaries.

Chunking was chosen because financial documents are too long to embed or retrieve as a single unit. If the entire document were one vector, the embedding would average too many concepts together. Smaller chunks make retrieval more targeted and allow the model to receive only the relevant parts of the document.

Alternatives include paragraph-based chunking, section-based chunking, semantic chunking, table-aware chunking, or hierarchical chunking. Paragraph and section chunking may preserve natural structure better, especially for transcripts. Table-aware chunking would likely be valuable for financial filings because many metrics live in tables. Hierarchical chunking is useful when documents are large and you need both broad section retrieval and fine-grained chunk retrieval.

The tradeoff is that chunks can be too small or too large. If chunks are too small, they may lose context, such as the company, period, or table heading. If chunks are too large, they dilute retrieval and increase token cost. Overlap helps reduce boundary problems, but it also increases the number of chunks and storage requirements.

### Context Windows

A context window is the amount of text a language model can process in one request. Even if a model supports a large context window, it does not mean that sending all available text is the best strategy. Long prompts increase cost and latency, and models can still miss relevant details inside long contexts.

Context windows mattered in this project because the Zero-Shot and Chain-of-Thought approaches used much larger prompts than RAG. They asked the model to process full documents or large portions of documents. RAG reduced the effective context by sending only the top 5 retrieved chunks, which lowered token usage and improved focus.

Alternatives to RAG for long-context handling include using a model with a larger context window, summarizing documents first, map-reduce extraction, or building a hierarchical agent. Larger context windows are convenient but expensive. Summarization can lose exact numerical details. Map-reduce can be robust but requires more orchestration.

The tradeoff is that RAG depends on retrieval quality, while long-context prompting depends on the model's ability to attend to the right information. In this project, RAG was better aligned with the extraction task because the needed facts were localized in specific chunks.

### Prompt Engineering

Prompt engineering is the design of instructions, context, output schema, and constraints given to the LLM. In this project, prompt engineering was used to compare direct extraction, step-by-step reasoning, and context-grounded extraction. The prompts asked for structured JSON outputs and included metric names from the configuration.

Prompt engineering was chosen because the project benchmarked prompting strategies rather than training a custom model. It allowed fast iteration across Zero-Shot, Chain-of-Thought, and RAG while keeping the same underlying LLM. It also allowed the system to enforce domain-specific behavior, such as marking missing metrics as "Not Available" instead of inventing them.

Alternatives include fine-tuning, function calling, JSON schema enforcement, constrained decoding, or rule-based post-processing. Fine-tuning may improve consistency but requires training data. Function calling or schema-enforced generation can improve output validity. Post-processing can clean outputs but cannot fix missing evidence.

The tradeoff is that prompts are not a full guarantee. Models may ignore instructions, produce malformed JSON, or mix up consolidated and standalone values. Strong prompts should therefore be combined with validation, parsing, retries, and evaluation.

### Chain-of-Thought Prompting

Chain-of-Thought prompting asks the model to reason through intermediate steps before producing a final answer. In this project, the CoT prompt guided the model to identify document structure, locate relevant metrics, verify extracted values, and then output JSON.

CoT was chosen as a benchmark because financial extraction can require reasoning about which value corresponds to which metric, whether a value is consolidated or standalone, and whether the period is correct. The hypothesis was that asking the model to reason step by step might reduce extraction mistakes.

Alternatives include direct prompting, RAG prompting, tool-based extraction, or hidden reasoning approaches where the model internally reasons but only returns final JSON. In many production systems, it is better to ask for concise justification or evidence rather than verbose reasoning because verbose CoT can increase cost and sometimes create false confidence.

The tradeoff observed in this kind of task is that CoT increases token usage and latency. It can improve reasoning but does not solve retrieval or grounding by itself. If the full document contains too much irrelevant text, asking the model to reason step by step over all of it may still be inefficient.

### Zero-Shot Prompting

Zero-Shot prompting means asking the model to perform the task directly without examples or retrieved context. In this project, the Zero-Shot baseline sent the document text and asked the model to extract the required financial metrics into JSON.

Zero-Shot was chosen because it is the simplest baseline and a useful comparison point. If a strong model can solve the task directly, then more complex RAG infrastructure may not be necessary. Including Zero-Shot made the benchmark more defensible because it showed whether retrieval actually improved the efficiency and quality profile.

Alternatives include few-shot prompting, Chain-of-Thought prompting, RAG, fine-tuning, or deterministic extraction. Few-shot prompting could improve output structure but would add tokens. RAG adds retrieval infrastructure but reduces final prompt size. Fine-tuning may improve style and schema adherence but does not automatically solve grounding.

The tradeoff is that Zero-Shot is easy to implement but often expensive and brittle for long documents. It sends a lot of irrelevant text to the model and relies on the model to locate the answer internally. In this project, Zero-Shot was slower and more expensive than RAG.

## Section 5: Why RAG Worked

RAG reduced latency because it reduced the number of input tokens passed to the LLM. Transformer-based language models must process the prompt tokens before generating an answer. When the prompt contains a full financial document, the model spends time attending over large amounts of irrelevant text. When the prompt contains only the top 5 relevant chunks, the input is much smaller, so inference is faster. In this project, RAG reduced average latency from about 22.3 seconds per document for Zero-Shot to about 5.7 seconds per document.

RAG reduced token cost for the same reason. Most hosted LLM APIs charge based on input and output tokens. Zero-Shot prompting sends thousands of tokens from the full document. RAG sends a much smaller prompt containing selected context. The project measured about 1,157 average tokens per RAG document compared with about 5,636 average tokens for Zero-Shot, which is roughly a 79% reduction. Because cost scales with tokens, this translated into a large cost reduction, with RAG costing about 9.6 times less than the Zero-Shot baseline across the run.

RAG improved accuracy because it gave the model more focused evidence. Instead of asking the model to search mentally through a long document, the retrieval layer supplied the chunks most likely to contain the requested values. This makes the model's task easier: it no longer has to both locate and extract across a long context; it mainly has to extract from a smaller, relevant context window.

RAG reduced hallucinations because the prompt explicitly constrained the model to use only the retrieved contexts. The model was instructed to mark metrics as unavailable if they were not present in the provided context. This matters in financial extraction because a plausible but unsupported number is worse than a missing value. By grounding the answer in retrieved chunks, RAG reduces the chance that the model invents values from general knowledge or confuses one period with another.

The biggest reason RAG worked in this project was not just vector search; it was document-aware vector search. A naive global FAISS search over all 1,501 chunks could retrieve a semantically similar revenue line from the wrong company or quarter. The SQLite metadata layer prevented that by restricting retrieval to the correct document before ranking chunks by semantic similarity. This is the kind of design choice interviewers care about because it shows you understand RAG failure modes, not just the happy path.

## Section 6: Interview Questions

### 1. What is RAG?

RAG stands for Retrieval-Augmented Generation. It is a pattern where the system first retrieves relevant information from an external knowledge source and then passes that information to a language model to generate an answer. In my project, the external knowledge source was a collection of financial document chunks embedded with Sentence Transformers and indexed in FAISS. For each extraction request, the system retrieved the top relevant chunks and gave them to LLaMA 3.3 70B as context. The benefit is that the model answers using evidence from the documents rather than relying only on its internal parameters or processing the entire document every time.

### 2. Why did you use RAG instead of just asking the LLM to read the full document?

Full-document prompting is simple, but it becomes inefficient and unreliable as documents get longer. Financial documents contain many repeated sections, tables, boilerplate, and similar metric names. If I send the whole document, the model uses many tokens and may focus on the wrong section. RAG lets me retrieve only the chunks most likely to contain the answer. In the benchmark, this reduced average token usage by about 79%, reduced latency by about 74%, and lowered cost significantly compared with the Zero-Shot baseline.

### 3. Why RAG over fine-tuning?

Fine-tuning and RAG solve different problems. Fine-tuning teaches a model behavior, style, or domain patterns, but it does not automatically give the model access to new quarterly filings or updated financial numbers. This project was about extracting facts from source documents that change every quarter, so grounding was more important than memorization. RAG was the better fit because it retrieves the current document evidence at query time. If I had a large labeled dataset and wanted more consistent output formatting, I might fine-tune later, but I would still likely keep RAG for document grounding.

### 4. What are embeddings, and why did you use them?

Embeddings are numerical vector representations of text. I used them because financial extraction cannot rely only on exact keyword matching. A user or prompt may ask for "net income," while the source document may say "profit after tax" or "net profit for the period." Embeddings allow the system to compare text based on semantic meaning rather than exact wording. In this project, each document chunk was converted into a 384-dimensional vector using `all-MiniLM-L6-v2`. A query was embedded into the same vector space, and FAISS compared the query vector with chunk vectors to retrieve semantically related chunks.

### 5. How are embeddings generated?

Embeddings are generated by passing text through a neural model trained to place semantically similar texts near each other in vector space. In my implementation, I used Sentence Transformers with the `all-MiniLM-L6-v2` model. The cleaned document text was split into chunks, each chunk was passed through the embedding model in batches, and the output vector was normalized. The normalized vectors were then stored in FAISS so that similarity search could be performed efficiently.

### 6. Why did you use `all-MiniLM-L6-v2`?

I used `all-MiniLM-L6-v2` because it is lightweight, fast, easy to run on CPU, and produces compact 384-dimensional embeddings. For a research-scale corpus of 1,501 chunks, it was a practical choice because it gave semantic retrieval capability without requiring expensive infrastructure. The tradeoff is that it is a general-purpose embedding model, not specifically trained on financial documents. For a production version, I would evaluate stronger models such as BGE, E5, `all-mpnet-base-v2`, or finance-domain embeddings.

### 7. Why cosine similarity?

Cosine similarity is commonly used for text embeddings because it measures the angle between vectors rather than their raw magnitude. When embeddings are normalized, cosine similarity captures semantic direction, which is usually what we care about in text retrieval. In my project, the vectors were L2-normalized and stored in FAISS using inner product search, so inner product became equivalent to cosine similarity. This made retrieval efficient while preserving the intended similarity metric.

### 8. Why not Euclidean distance?

Euclidean distance can work for some embedding spaces, but for many text embedding models cosine similarity is the more natural default because semantic similarity is represented more by vector direction than by absolute distance. Euclidean distance can be affected by vector magnitude, while normalized cosine similarity avoids that. Since my embeddings were normalized, inner product and cosine similarity gave a clean and efficient retrieval setup.

### 9. Why vector databases?

Vector databases or vector indexes are used because embeddings are high-dimensional numerical vectors, and we need efficient ways to search them. If I had to compare every query vector against every chunk vector manually at large scale, retrieval would become slow. FAISS acts as a local vector index that can retrieve the most similar chunks quickly. In production, a vector database would also help with persistence, filtering, scaling, access control, and observability.

### 10. Why did you choose FAISS?

FAISS was a good fit because the project needed fast local vector search without external infrastructure. It is widely used, efficient, and transparent. Since my corpus had only 1,501 chunks, I could use an exact flat index rather than a more complex approximate index. I chose `IndexFlatIP` with normalized embeddings, which gave exact cosine-like similarity search. If the corpus grew to millions of chunks, I would consider IVF, HNSW, product quantization, or a managed vector database.

### 11. How does vector retrieval work in your project?

The system first embeds the query using the same Sentence Transformer model used for the document chunks. Then it filters candidate chunks by metadata such as company, quarter, year, and document type using SQLite. For those candidate chunks, it reconstructs their FAISS vectors and computes similarity against the query embedding. Finally, it returns the top-k chunks with the highest similarity scores. This design avoids retrieving the wrong company's or wrong quarter's financial numbers.

### 12. What indexing methods exist in FAISS?

FAISS supports exact and approximate indexing methods. A flat index such as `IndexFlatIP` or `IndexFlatL2` performs exact search and is simple but can become slower at very large scale. IVF indexes partition the vector space into clusters and search only selected clusters, which improves speed at the cost of possible recall loss. HNSW uses a graph-based structure for approximate nearest neighbor search. Product quantization compresses vectors to reduce memory usage. For my scale, exact flat search was appropriate because it was simple, accurate, and fast enough.

### 13. Why did you use SQLite with FAISS?

FAISS is excellent for vector similarity search, but it is not a relational metadata database. My retrieval problem required filtering by company, quarter, year, and document type. SQLite handled those structured filters reliably. The combination worked well because SQLite selected the correct document's chunks, and FAISS ranked those chunks semantically. This was especially important because financial documents from different quarters use almost identical language.

### 14. What problem did metadata filtering solve?

Metadata filtering solved the cross-document confusion problem. In financial corpora, many chunks are semantically similar because every report talks about revenue, profit, EPS, margins, and total income. A global semantic search could retrieve a revenue chunk from Dabur Q3 FY2025 when the query asks about Britannia Q1 FY2024. By filtering by company, quarter, year, and document type before semantic ranking, the system ensured that retrieved chunks came from the correct document.

### 15. What is Zero-Shot prompting?

Zero-Shot prompting is when you ask the model to perform a task directly without examples. In my project, the Zero-Shot baseline sent the document text and asked the model to extract financial metrics into a structured JSON format. It was useful as a baseline because it showed what a strong LLM could do without retrieval or special reasoning. The downside was that it required sending much more context, which increased cost and latency.

### 16. What is Chain-of-Thought prompting?

Chain-of-Thought prompting asks the model to reason step by step before producing the final answer. In this project, the CoT prompt asked the model to identify relevant sections, locate metrics, verify values, and then output structured JSON. The idea was to test whether explicit reasoning improves financial extraction. The tradeoff is that CoT usually increases output tokens and latency, and it still does not solve the problem of locating the right evidence inside a long document.

### 17. How would you compare Zero-Shot, CoT, and RAG?

Zero-Shot is simplest and useful as a baseline, but it sends a lot of text and relies on the model to find the answer internally. Chain-of-Thought adds reasoning and can improve complex decision-making, but it increases token usage and may still be distracted by irrelevant context. RAG adds a retrieval layer that narrows the context before generation. In my project, RAG was the most practical approach because it reduced tokens, latency, and cost while giving the model more focused evidence.

### 18. What are the strengths and weaknesses of RAG?

RAG's strength is that it grounds the LLM in external evidence, supports fresh documents, reduces prompt size, and can make answers more traceable. Its weakness is that the final answer is only as good as the retrieved context. If chunking is poor or retrieval misses the relevant section, the model may fail even if the LLM itself is strong. RAG also adds engineering complexity because you need an embedding pipeline, vector index, metadata store, retrieval logic, and evaluation.

### 19. What are the strengths and weaknesses of Zero-Shot prompting?

Zero-Shot prompting is easy to implement and requires no retrieval infrastructure. It is a good first baseline because it tells you how much the base model can do directly. Its weakness is that it does not scale well to long documents because token usage, latency, and cost grow with document length. It also gives the model too much irrelevant information, which can lead to missed values or confusion between similar sections.

### 20. What are the strengths and weaknesses of Chain-of-Thought prompting?

Chain-of-Thought can help the model reason through multi-step tasks and avoid some shallow mistakes. It is useful when the model needs to compare values, interpret instructions, or explain why it selected a result. Its weakness is that it increases token usage and can produce reasoning that sounds convincing even when it is wrong. For extraction tasks, I would use CoT carefully and prefer short evidence-based justifications over long reasoning traces.

### 21. What metrics did you evaluate?

For financial metrics, I evaluated exact match with numerical tolerance, F1 score, and MAPE. The tolerance matters because extracted financial values may have formatting differences, units, or small rounding differences. For transcript commentary, I used text similarity, ROUGE-L, and BLEU. I also evaluated efficiency through token usage, cost, latency, throughput, and RAG-specific retrieval overhead. This allowed me to compare methods not only by accuracy but also by practical deployment cost.

### 22. Why use F1 for extraction?

F1 is useful because extraction has both missing-value and incorrect-value failure modes. Precision captures how many extracted values were correct, while recall captures how many expected values were found. F1 balances those two. In financial extraction, a system that extracts very few values may have high precision but poor recall, while a system that guesses everything may have better recall but poor precision. F1 helps compare those tradeoffs.

### 23. Why use MAPE?

MAPE, or Mean Absolute Percentage Error, measures the percentage difference between predicted and ground-truth numerical values. It is useful for financial numbers because the absolute error must be interpreted relative to the size of the value. Being off by 10 crores matters differently for a 50-crore metric than for a 5,000-crore metric. MAPE gives a normalized view of numerical error.

### 24. Why use ROUGE-L and BLEU for transcript commentary?

ROUGE-L and BLEU are text overlap metrics, so they provide a rough way to compare generated commentary with reference commentary. ROUGE-L focuses on longest common subsequence and is useful for capturing sequence similarity. BLEU looks at n-gram overlap and brevity. I would not claim they fully measure semantic quality, but they are useful baseline metrics for automated comparison. For production, I would add human evaluation or LLM-as-judge with a strict rubric.

### 25. What was the biggest technical challenge?

The biggest technical challenge was retrieval precision in a homogeneous corpus. Financial documents across companies and quarters contain extremely similar language. A naive vector search can retrieve the wrong document because "revenue from operations" looks semantically similar everywhere. The solution was document-aware retrieval: first filter with SQLite metadata, then rank with FAISS similarity. That made the RAG system much more reliable for financial extraction.

### 26. What would you improve if you had more time?

I would improve retrieval evaluation, add hybrid search, make chunking more table-aware, and harden the output parser. Hybrid search would combine semantic retrieval with lexical matching for exact metric names. Table-aware chunking would preserve financial tables better than fixed-size chunks. I would also add schema validation and better parsing for consolidated versus standalone values. Finally, I would evaluate retrieval quality directly with precision@k, recall@k, MRR, and nDCG rather than only evaluating final extraction.

### 27. How would you scale this to 1 million documents?

At 1 million documents, I would separate ingestion, indexing, retrieval, and generation into services. The ingestion pipeline would parse documents asynchronously, chunk them, generate embeddings in batches, and store metadata in a scalable database such as PostgreSQL or a document store. The vector index would move from a local FAISS flat index to a scalable ANN system such as FAISS IVF/HNSW, Milvus, Weaviate, Pinecone, or pgvector depending on requirements. I would also add tenant and document-level filters, caching, observability, index versioning, and background re-indexing.

### 28. How would you reduce latency further?

I would reduce latency at multiple layers. At retrieval time, I would cache frequent query embeddings and retrieval results. At generation time, I would shorten prompts, reduce top-k where possible, use a smaller model for easier extractions, and use structured extraction prompts that avoid unnecessary output tokens. I would also batch embedding jobs during ingestion rather than computing them at query time. For production, I might use a two-stage model setup: a smaller model for extraction when the retrieved context is straightforward, and a larger model only for ambiguous cases.

### 29. How would you evaluate retrieval quality?

I would create a retrieval test set where each query has known relevant chunks or relevant documents. Then I would measure precision@k, recall@k, MRR, and nDCG. Precision@k tells me how many retrieved chunks are relevant. Recall@k tells me whether the system retrieved the needed evidence. MRR tells me how high the first relevant chunk appears. nDCG rewards ranking the most relevant chunks higher. I would also inspect failure cases manually because retrieval errors in financial documents often come from wrong-quarter or wrong-company confusion.

### 30. How would you handle hallucinations?

I would reduce hallucinations by grounding the model in retrieved context, instructing it to answer only from that context, requiring citations, and allowing "Not Available" when evidence is missing. I would validate outputs against expected schemas and flag unsupported values. For high-stakes financial use cases, I would also keep source snippets attached to each extracted metric so a human reviewer can verify the evidence quickly.

### 31. How would you handle wrong or missing retrieval?

I would use retrieval diagnostics and fallback strategies. If document-aware retrieval returns too few chunks, the system can widen the filter from exact document to company and document type, and only then to global semantic search. I would also use hybrid search to catch exact metric terms, reranking to improve ordering, and query expansion to include synonyms such as "net income," "profit after tax," and "net profit." For production, I would log retrieved chunks and build an evaluation set from retrieval failures.

### 32. Why did you use top-k equals 5?

Top-k equals 5 is a practical balance between context coverage and prompt size. If k is too low, the system may miss relevant evidence. If k is too high, the prompt becomes longer and may include distracting context. In my project, top 5 gave the LLM enough context for common financial metrics while preserving the efficiency advantage of RAG. In a production system, I would tune k using retrieval recall and extraction accuracy.

### 33. What is reranking, and would it help here?

Reranking is a second-stage retrieval step where an initial set of candidates is retrieved quickly, then a more accurate model reorders them. A cross-encoder reranker, for example, reads the query and candidate chunk together and scores relevance more precisely than embedding similarity alone. Reranking could help in this project because financial chunks can be semantically similar. The tradeoff is added latency and compute cost, so I would evaluate whether reranking improves final extraction enough to justify it.

### 34. What is hybrid search?

Hybrid search combines semantic vector retrieval with keyword or lexical retrieval such as BM25. This is useful in financial documents because exact metric names and numbers matter, but wording can also vary. Vector search can handle synonyms, while keyword search can catch exact phrases like "Basic EPS" or "Revenue from operations." If I scaled this project, hybrid search would be one of the first retrieval improvements I would add.

### 35. How did you handle structured output?

The prompts asked the model to return structured JSON with metric names, values, units, and in the RAG case source context or confidence information. The purpose was to make outputs machine-readable for evaluation. In a more robust production version, I would add stricter JSON schema validation, retries on invalid output, and possibly function calling or constrained decoding if the model provider supports it.

### 36. How did you handle consolidated versus standalone financial values?

This is an important financial extraction issue because filings often contain both consolidated and standalone statements. The prompts and outputs attempted to preserve that distinction by structuring values under consolidated and standalone fields where appropriate. The evaluator had a known limitation where nested structures were not always parsed correctly, which suppressed some reported accuracy numbers. In an interview, I would mention this honestly and explain that fixing the parser to recursively handle nested financial values would be a priority.

### 37. What did you learn from comparing the three methods?

The key lesson was that a stronger prompt does not automatically beat a better system architecture. Chain-of-Thought can help the model reason, but it still processes large context and spends more tokens. Zero-Shot is simple but inefficient. RAG changes the problem by retrieving focused evidence first. For this financial extraction task, the system-level improvement from retrieval mattered more than simply asking the model to think harder.

### 38. How would you make this production-ready?

I would add robust document ingestion, monitoring, schema validation, retrieval evaluation, human review workflows, and data versioning. I would replace local-only storage with production databases, add access controls, and track every extracted value back to source evidence. I would also build dashboards for latency, cost, extraction accuracy, retrieval recall, and failure cases. For financial workflows, auditability is essential, so every answer should include traceable source context.

### 39. What are the limitations of your project?

The corpus was relatively small, with 32 documents from two companies, so the results should be treated as a focused benchmark rather than a universal claim. The evaluator also had a known parsing issue around nested outputs, which likely understated some accuracy values. The chunking strategy was simple and could be improved with table-aware or section-aware chunking. Finally, the system used a general embedding model rather than a finance-specific embedding model, so retrieval could likely be improved.

### 40. Why is this project relevant to an AI startup?

This project is relevant because it demonstrates practical LLM system design: choosing baselines, building a RAG pipeline, managing retrieval quality, measuring cost and latency, and evaluating outputs against ground truth. Startups care about systems that work under real constraints, not just model demos. The project shows that I can take a messy document problem, design an end-to-end pipeline, benchmark alternatives, identify failure modes, and explain tradeoffs clearly.

## Section 7: Aggressive Follow-Up Questions

### 1. Why cosine similarity?

Cosine similarity is appropriate because the embeddings are normalized and semantic similarity in text embeddings is usually represented by vector direction. In my project, I used FAISS inner product on L2-normalized vectors, so inner product behaved like cosine similarity. This made the implementation efficient while matching the similarity metric typically used for Sentence Transformer embeddings.

### 2. Why not Euclidean distance?

Euclidean distance is not wrong, but it can be more sensitive to vector magnitude. Since the goal was semantic similarity between text chunks and queries, normalized cosine similarity was a cleaner choice. If I wanted to compare metrics rigorously, I would run retrieval evaluation with both cosine and Euclidean distance and compare recall@k and downstream extraction accuracy.

### 3. Why not fine-tune the LLM?

Fine-tuning would help if the problem were mostly about teaching the model a format or repeated task behavior. My problem was primarily grounding: each quarter has new financial facts that the model must read from documents. Fine-tuning would not make the model know a new quarterly filing unless the filing was included in training, which is not practical. RAG is better when facts are external, dynamic, and need to be traceable.

### 4. Why not keyword search?

Keyword search is useful, but financial documents often use synonyms and variations. For example, "net income," "profit after tax," and "net profit for the period" may refer to related concepts. Embeddings help retrieve semantically related text even when wording differs. That said, keyword search is strong for exact financial terms, so a production version should probably use hybrid search rather than pure vector search.

### 5. Why not use only SQL?

SQL is great for structured metadata, but the financial text itself is unstructured. SQL can filter by company, quarter, and document type, but it cannot easily understand that "profit after tax" is semantically related to "net income." That is why the project used SQLite for metadata filtering and FAISS for semantic ranking. The two systems solve different parts of the retrieval problem.

### 6. Why not use only FAISS without SQLite?

Using only FAISS would risk retrieving semantically similar chunks from the wrong document. Since all quarterly financial documents contain similar terms, global vector search can confuse company and period. SQLite solved this by constraining the candidate set before vector ranking. In finance, correct entity and time period are as important as semantic relevance.

### 7. Why use FAISS instead of Pinecone or Weaviate?

FAISS was appropriate because this was a local research pipeline with 1,501 chunks. It gave fast exact search without needing a managed service. Pinecone or Weaviate would be stronger choices for production if I needed distributed indexing, metadata filtering at scale, dashboards, access control, and operational support. For this project, FAISS kept the system simple and transparent.

### 8. Why `IndexFlatIP`?

`IndexFlatIP` performs exact inner-product search. Because the embeddings were normalized, inner product represented cosine similarity. At the project's scale, exact search was fast enough and avoided approximation errors. If the corpus grew substantially, I would consider approximate methods like IVF or HNSW.

### 9. Why not HNSW?

HNSW is useful for approximate nearest neighbor search at larger scale, but it adds tuning complexity and may trade off some recall for speed. With only 1,501 chunks, an exact flat index was simpler and fully accurate. I would move to HNSW or IVF only when exact search became too slow or memory-heavy.

### 10. Why not use a finance-specific embedding model?

A finance-specific embedding model could improve retrieval, especially for subtle distinctions between financial metrics. I started with `all-MiniLM-L6-v2` because it is fast, lightweight, and reliable for a research pipeline. A strong next step would be to benchmark domain-specific embeddings against MiniLM using retrieval metrics and final extraction accuracy.

### 11. Why chunk size 1,000?

The chunk size was a practical compromise. It is large enough to preserve local context around financial tables and commentary, but small enough to keep retrieval focused. The 200 overlap helps when metric labels and values fall near chunk boundaries. I would not claim 1,000 is universally optimal; I would tune chunk size using retrieval recall and extraction accuracy.

### 12. Why not smaller chunks?

Smaller chunks can improve precision, but they may lose important context such as table headings, period labels, units, or whether values are consolidated or standalone. In financial extraction, losing the row or column context can be dangerous. Smaller chunks might work better with hierarchical or table-aware chunking, but fixed small chunks alone could fragment evidence.

### 13. Why not larger chunks?

Larger chunks preserve more context, but they reduce retrieval precision and increase prompt tokens. If a chunk contains too much unrelated text, the LLM still has to search within it. The goal of RAG is to reduce the model's context to the most relevant evidence, so chunks should not be so large that they recreate the full-document problem.

### 14. Why top-k equals 5?

Top-k equals 5 gave enough evidence for common metrics while keeping prompts compact. A lower k might miss relevant chunks, while a higher k would increase cost and potentially add distractors. In a production setup, I would tune k using retrieval recall@k and downstream extraction accuracy rather than choosing it manually.

### 15. Why did RAG reduce cost?

RAG reduced cost because it reduced input tokens. LLM API cost is usually proportional to input and output tokens. Instead of sending the whole document, RAG sent only the retrieved chunks. In my benchmark, RAG used about 1,157 tokens per document compared with about 5,636 for Zero-Shot, so the cost dropped substantially.

### 16. Why did RAG reduce latency?

RAG reduced latency because the model processed a much smaller prompt. Transformer inference time grows with context length, so shorter prompts are faster. The retrieval step adds some overhead, but in this project the retrieval overhead was much smaller than the time saved by reducing the LLM input context.

### 17. Why did RAG improve accuracy?

RAG improved accuracy because it focused the LLM on relevant evidence. The model did not need to scan the full document internally. It received selected chunks likely to contain the metric values. This reduces distraction and makes the extraction task simpler.

### 18. What if retrieval returns the wrong chunk?

If retrieval returns the wrong chunk, the LLM may produce a wrong or missing answer. That is the main risk in RAG. My mitigation was document-aware filtering through SQLite, which reduced wrong-company and wrong-quarter retrieval. Additional mitigations would include hybrid search, reranking, query expansion, and retrieval evaluation.

### 19. What if the answer is spread across multiple chunks?

If the answer is spread across multiple chunks, top-k retrieval and overlap help, but they may not fully solve the issue. For financial tables, the label, unit, and value may be separated. A better production solution would use table-aware parsing, section-aware chunking, or hierarchical retrieval where the system retrieves both the relevant section and the exact local chunk.

### 20. How do you know the retrieved chunk is relevant?

In the current project, relevance was inferred through similarity score and final extraction performance. A stronger evaluation would label relevant chunks for a set of queries and compute precision@k, recall@k, MRR, and nDCG. I would also manually inspect failures because retrieval errors are often obvious when the chunk is from the wrong quarter or wrong company.

### 21. Why use LLaMA 3.3 70B instead of a smaller model?

The extraction task requires following detailed instructions, handling financial terminology, and producing structured outputs. A 70B model gives stronger reasoning and instruction-following than smaller models. However, once RAG narrows the context, a smaller model might be sufficient for many cases. A production system could route easy extractions to a smaller model and ambiguous ones to a larger model.

### 22. Why use Groq?

Groq provided fast and cost-effective inference for LLaMA 3.3 70B, which made repeated benchmarking practical. The project needed to run multiple methods across many documents and track latency and cost. Groq's speed helped keep experimentation manageable.

### 23. Why temperature 0.1?

A low temperature is appropriate for extraction because the goal is accuracy and consistency, not creativity. Financial extraction should be deterministic and grounded. A higher temperature could increase variation and hallucination risk. Temperature 0.1 still allows the model to follow instructions while keeping outputs stable.

### 24. Why evaluate cost and latency, not just accuracy?

In applied LLM systems, accuracy alone is not enough. A method that is slightly more accurate but ten times more expensive may not be practical. Startups especially care about unit economics and user experience. By measuring tokens, latency, and cost, the project showed that RAG was not only accurate but also more deployable.

### 25. Why did the reported accuracy look low?

The reported accuracy was affected by an evaluator parsing issue. Some CoT and RAG outputs used nested structures such as consolidated and standalone values, while the numerical extractor expected a direct `value` key. That meant some correct extractions could be counted as missing. I would explain this as a known limitation and say that fixing recursive output parsing would be one of the first improvements.

### 26. How would you prevent JSON formatting errors?

I would use schema validation, retry logic, and provider-level JSON mode or function calling where available. I would also keep prompts explicit and include examples of the expected schema. In production, I would treat invalid JSON as a recoverable error and retry with a stricter repair prompt or constrained decoder.

### 27. How would you handle tables better?

I would use table-aware PDF extraction and preserve row-column structure instead of flattening everything into plain text. Financial metrics often depend on table headers, units, and period columns. A better system would extract tables into structured representations and either retrieve rows directly or include table metadata in the chunks.

### 28. How would you handle new companies?

The system was config-driven, so onboarding a new company would involve adding company-specific metrics and ensuring document metadata is extracted correctly. The generic pipeline of cleaning, chunking, embedding, retrieval, and extraction would remain the same. For production, I would also add validation cases for each new company's filing format.

### 29. How would you handle different document formats?

I would make preprocessing modular. PDFs, HTML filings, Excel files, and transcripts may need different parsers, but they can all be normalized into a common document schema with text, tables, metadata, and sections. Once normalized, the downstream RAG and extraction pipeline can operate consistently.

### 30. What is the one thing you would emphasize about this project?

I would emphasize that the project is not just "I used RAG." The important part is that I identified a real RAG failure mode in homogeneous financial documents and addressed it with document-aware retrieval. Combining metadata filtering with vector ranking made the system more reliable, and the benchmark showed clear improvements in cost and latency.

## Section 8: Red Flags

One red flag answer would be saying, "RAG is always more accurate than fine-tuning." That is too simplistic. A stronger answer is that RAG and fine-tuning solve different problems. RAG is better when the answer depends on external, changing documents, while fine-tuning is better for learning behavior, style, or domain patterns from training data.

Another red flag would be saying, "FAISS is a vector database." FAISS is a vector search library or vector index, not a full database. It does not by itself provide rich metadata filtering, access control, distributed storage, or production management features. In this project, that is why SQLite was used alongside FAISS.

It would also be weak to say, "Embeddings understand facts." Embeddings capture semantic similarity, but they do not verify factual correctness. A chunk can be semantically similar and still be from the wrong quarter. That distinction is central to explaining why metadata filtering mattered.

A dangerous answer would be saying, "Cosine similarity proves the answer is correct." Cosine similarity only tells us that two pieces of text are close in embedding space. It does not prove that the retrieved chunk contains the correct value. Correctness requires evidence, metadata constraints, and evaluation against ground truth.

Another red flag is claiming that Chain-of-Thought always improves results. CoT can help reasoning, but it increases tokens and can produce convincing but incorrect reasoning. For extraction tasks, grounding and evidence selection may matter more than verbose reasoning.

It would be weak to avoid discussing limitations. A strong candidate can say that the corpus was small, the evaluator had a parsing bug, chunking could be improved, and retrieval quality should be evaluated directly. Interviewers trust candidates more when they can explain failure modes honestly.

A poor answer would be saying, "The LLM reads the document like a human analyst." LLMs process token sequences and can miss or confuse details in long contexts. The point of RAG is to structure the input so the model receives more relevant evidence.

Another red flag is saying, "SQLite made retrieval semantic." SQLite did not perform semantic search. SQLite performed structured filtering. FAISS performed vector similarity search. The strength of the system came from combining the two.

It would also be risky to say, "The project is production-ready as is." The current project is a research pipeline and benchmark. A production system would need stronger validation, monitoring, scalable storage, access control, human review workflows, and better retrieval evaluation.

A final red flag is overclaiming the evaluation results. The best way to present the results is to emphasize the clear efficiency wins and the comparative trend, while acknowledging that the reported accuracy numbers were affected by a parser issue. That shows maturity and avoids sounding like you are hiding weaknesses.

## Section 9: What I Must Know Before Monday

### Critical

You must be able to explain the project in 30 seconds without rambling. The core answer should mention the problem, the three methods compared, the RAG architecture, the actual stack, and the measured efficiency improvements.

You must deeply understand RAG. Be ready to explain retrieval, augmentation, generation, why RAG helps with long documents, and why RAG is different from fine-tuning. The most important sentence to remember is: "RAG grounds the model in external evidence at query time, while fine-tuning changes model behavior but does not automatically give it fresh document knowledge."

You must understand embeddings and vector search. Be ready to explain that embeddings convert text into vectors, similarity search retrieves semantically related chunks, and cosine similarity compares vector direction. You should also be able to explain why embeddings alone are not enough for financial documents because semantically similar chunks can still belong to the wrong company or quarter.

You must understand the FAISS plus SQLite design. This is the strongest technical part of the project. Say that FAISS handled vector ranking, while SQLite handled metadata filtering. The reason this mattered is that financial filings are homogeneous, so metadata-first retrieval prevented cross-document confusion.

You must know the business problem. The project was not built for fun; it automates a real analyst workflow where humans manually extract financial metrics and commentary from long filings and transcripts. The value is faster extraction, lower cost, better consistency, and traceability to source documents.

You must know the measured efficiency story. RAG used about 79% fewer tokens, reduced latency by about 74%, and was about 9.6 times cheaper than Zero-Shot. These numbers are easy for interviewers to remember, so they should be part of your main pitch.

You must be able to explain limitations honestly. The corpus was small, the reported accuracy had a parsing issue, fixed-size chunking is not ideal for tables, and retrieval quality should be evaluated more directly. This does not weaken your project; it makes you sound like an engineer who understands evaluation.

### Important

You should understand Zero-Shot, Chain-of-Thought, and RAG as competing prompting strategies. Zero-Shot is simple but expensive for long documents. CoT adds reasoning but increases tokens and still needs good evidence. RAG retrieves evidence first and makes the generation step more focused.

You should understand chunking tradeoffs. Small chunks can lose context, large chunks can add noise, and overlap helps avoid boundary issues. For financial documents, table-aware or section-aware chunking would likely improve the system.

You should understand evaluation metrics. Exact match with tolerance is used for numbers, F1 balances precision and recall, MAPE measures relative numerical error, and ROUGE-L/BLEU provide rough text-overlap metrics for commentary. You should also say that retrieval quality should be measured with precision@k, recall@k, MRR, and nDCG.

You should understand why low temperature was used. Extraction is not a creative task, so the model should be deterministic and grounded. Temperature 0.1 helps produce more stable outputs.

You should understand scaling. At 1 million documents, you would move from local files and local FAISS to asynchronous ingestion, scalable vector indexing, metadata databases, caching, monitoring, access control, and index versioning.

You should understand hallucination mitigation. The answer is not "use a better model." The answer is retrieval grounding, source citations, schema validation, low temperature, "Not Available" behavior, and human review for high-stakes workflows.

### Nice-to-Know

It is useful to know FAISS index types such as Flat, IVF, HNSW, and product quantization. You do not need to explain every detail, but you should know that Flat is exact and simple, while IVF and HNSW are approximate methods used for larger-scale search.

It is useful to know hybrid search. If an interviewer asks how to improve retrieval, say that combining BM25 keyword search with vector search would likely help because financial extraction needs both exact metric names and semantic synonym handling.

It is useful to know reranking. A cross-encoder reranker can improve ordering by scoring query-chunk pairs more deeply than embedding similarity, but it adds latency. This is a good follow-up improvement to mention.

It is useful to know table-aware parsing. Financial values often live in tables, and plain text chunking can lose row-column relationships. A production version should preserve table structure and period headers.

It is useful to know model routing. A production system could use a smaller cheaper model for straightforward extractions and a larger model for ambiguous cases. That shows startup-oriented thinking around cost and latency.

It is useful to know that RAG systems need observability. You should log retrieved chunks, similarity scores, prompt tokens, output tokens, latency, cost, parse failures, and human corrections. Without observability, RAG failure modes are hard to diagnose.

The final interview mindset is this: do not present the project as a perfect academic benchmark. Present it as a practical applied LLM system where you compared methods, found that RAG had the best cost-latency-quality tradeoff, discovered that naive semantic search is risky in homogeneous financial documents, and solved that with metadata-aware retrieval. That is exactly the kind of reasoning AI startups want to hear.




