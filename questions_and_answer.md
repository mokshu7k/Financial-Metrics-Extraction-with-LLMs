Q1. can i correctly explain how the latency, cost, token count was measured?
---------------------------------------------------------------------------

I’ll inspect the efficiency-tracking code and a sample output so I can tell you exactly how latency, token count, and cost were measured in this project.

The code shows token counts come directly from Groq API usage fields, while cost is calculated from those counts using a local pricing table. I’ll check the exact API-call timing boundaries so you can explain latency precisely.

One caution: the saved CSV report I opened has different aggregate numbers than the ones in the interview guide, so you should explain the measurement method confidently, but avoid overclaiming exact numbers unless you know which report/run you are citing. Yes, you can correctly explain the measurement method. The clean interview explanation is:

“Latency, token count, and cost were measured per LLM API call and then aggregated across documents for each prompting strategy. For each Zero-Shot, CoT, and RAG run, I captured the prompt tokens and completion tokens from the Groq API response usage object. Total tokens were computed as prompt tokens plus completion tokens. Latency was measured as wall-clock time around the LLM API call, from immediately before the API request to immediately after the response returned. Cost was then calculated using the token counts and the configured per-token pricing for llama-3.3-70b-versatile.”

More specifically:

Token count came from the API response:

prompt_tokens = response.usage.prompt_tokens
completion_tokens = response.usage.completion_tokens
total_tokens = prompt_tokens + completion_tokens
Latency was measured around the LLM call:

start_time = datetime.now()
response = api_client.chat.completions.create(...)
latency = (datetime.now() - start_time).total_seconds()
Cost was calculated locally using the project’s pricing table:

input cost  = prompt_tokens * 0.00059 / 1000
output cost = completion_tokens * 0.00079 / 1000
total cost  = input cost + output cost
For RAG, retrieval time was also tracked separately as retrieval_time_seconds, but the main latency_seconds field is the LLM call latency, not necessarily the entire end-to-end pipeline time including preprocessing, chunking, embedding, and retrieval.

Important nuance for interviews: say “API-call latency” or “generation latency,” not full pipeline latency, unless you intentionally include retrieval/preprocessing. Also, your repo has multiple reports/runs with different aggregate numbers, so cite one specific saved report if asked for exact values. The method is defensible; just be precise about which run produced the numbers.

---------------------------------------------------------------------------
Q2. This company would focus a lot on the ingestion part as well as how exactly i made it such that in the RAG part it was easier to read financial text. How did i improve or make it easier to get the metrics. What i was thinking to answer was that i extracted the metrics using a combination of keyword matching and semantic retrieval. Since i want the output for both the earning call reports and the quarterly fillings i have to focus on both the keyword match and the semantic similarity. 
- One more question is that, you havent given much about the evaluation metrics and how i calculated them for both the earning call for the comentative metrics and the quarterly reports for the metrics like profit, revenue, etc
---------------------------------------------------------------------------

Yes, your answer direction is good, but I would phrase it more precisely:

“I did not rely on pure semantic retrieval alone. I made the financial text easier for RAG by doing domain-specific ingestion first: PDF extraction, financial text cleaning, currency and number normalization, document metadata extraction, transcript sectioning, and regex/keyword-based metric detection. Then, at retrieval time, I used metadata-filtered semantic retrieval: SQLite first narrowed chunks to the correct company, quarter, year, and document type, and FAISS ranked those chunks by embedding similarity. So the system combined keyword/regex awareness during ingestion with semantic retrieval during RAG.”

That is stronger than saying only “keyword matching + semantic retrieval,” because your actual code does not implement a full BM25-style hybrid retriever. It uses keyword/regex patterns mainly to clean, tag, detect, and structure financial text, while retrieval is mostly metadata-filtered semantic search.

How To Explain Ingestion
A strong interview answer would be:

“The ingestion layer was important because financial PDFs are not clean text. I first extracted text from PDFs using pdfplumber, then cleaned the text differently depending on whether the document was a quarterly filing or an earnings call transcript. For financial filings, I normalized currency symbols like rupees into INR, removed page numbers and regulatory boilerplate, normalized whitespace, and removed commas from numbers so values like 4,010.7 became easier to parse. For transcripts, I removed timestamps, standardized speaker labels, and tried to separate management discussion from Q&A sections.”

This is grounded in src/data_preprocessing/text_cleaning.py, where financial filings and transcripts have separate cleaning functions.

Then say:

“I also extracted metadata from filenames, such as company, quarter, year, and document type. That metadata became crucial later because financial text is repetitive. Without metadata, a query for Britannia Q1 revenue might retrieve a Dabur Q3 revenue chunk because the wording is very similar. So ingestion was not just cleaning text; it created the metadata structure that made retrieval reliable.”

That maps directly to fields like company, quarter, year, and document type in the ingestion and chunk metadata.

How You Made RAG Better For Financial Text
Your best answer should emphasize three things: normalization, chunk metadata, and document-aware retrieval.

“The first improvement was normalization. Financial documents have lots of formatting noise: currency symbols, commas in numbers, page headers, repeated regulatory text, transcript timestamps, and speaker labels. Cleaning this made the text more consistent before embedding and prompting.”

“The second improvement was chunk-level metadata. Each chunk stored not only the text, but also company, quarter, year, document type, section type, token count, and a contains_financial_data flag. That made the chunks more useful than plain text fragments.”

“The third and most important improvement was document-aware retrieval. Instead of doing global vector search across all 1,500+ chunks, I first filtered chunks using SQLite by company, quarter, year, and document type. Only after that did I rank the candidate chunks semantically using FAISS. This solved the main RAG failure mode in financial documents: many chunks across different quarters are semantically similar but factually different.”

This is the key startup-style answer. It shows you understand ingestion is not separate from RAG; ingestion creates the structure that makes RAG reliable.

How To Describe Keyword Matching
You can say this, but be precise:

“I used keyword and regex patterns during preprocessing and chunking to identify financial metric-heavy text and to define the metrics the system should extract. For example, the config contained patterns for revenue, net profit, EPS, margins, assets, liabilities, and company-specific metrics. These patterns helped detect financial content and keep the extraction schema aligned with the business metrics. Then semantic retrieval handled flexible matching when wording varied, such as net income, profit after tax, or net profit for the period.”

Avoid saying:

“I built a keyword search + vector search hybrid retriever.”

That sounds like BM25 + dense retrieval, and your code does not clearly implement that as the main retrieval path. Better wording:

“It was regex/keyword-assisted ingestion plus metadata-filtered semantic retrieval.”

Evaluation Metrics Explanation
For quarterly filings, you evaluated structured numerical extraction. The predicted metrics were compared against ground-truth JSON values. The evaluator used:

Exact Match with tolerance: A prediction counted as correct if the numeric value was close enough to ground truth. For normal numerical metrics, the tolerance was 5%. For percentage metrics like margins, the tolerance was 2 percentage points. This matters because financial values can have rounding differences or formatting differences.

F1 Score: You treated extraction like a precision-recall problem. If the model extracted a correct value, it helped precision and recall. If it missed a metric, that hurt recall. If it extracted a wrong value, that hurt precision. F1 balanced these two.

MAPE: Mean Absolute Percentage Error measured how far the predicted number was from the ground truth in percentage terms. This is useful because a 10-crore error means different things depending on whether the true value is 100 crores or 5,000 crores.

A good spoken answer:

“For quarterly filings, I evaluated the extracted numerical metrics against manually prepared ground truth. I used tolerance-based exact match because financial values can have rounding or formatting differences. For normal numerical values I used a 5% tolerance, and for percentages like margins I used a 2-percentage-point tolerance. I then calculated precision, recall, and F1 based on correct, missing, and incorrect predictions. I also calculated MAPE to measure the magnitude of numerical error relative to the true value.”

For earnings call transcripts, you evaluated commentary extraction, not exact numerical values. The system compared predicted commentary against ground-truth commentary across categories like revenue performance, profitability, business outlook, key challenges, strategic initiatives, and market conditions.

The evaluator used:

Text Similarity: It used SequenceMatcher to compare predicted and reference text after lowercasing and stripping whitespace.

ROUGE-L: It computed longest common subsequence overlap between predicted and reference commentary. This rewards answers that preserve the same important sequence of words or ideas.

BLEU: It used unigram and bigram overlap with a brevity penalty. This checks how much generated commentary overlaps with reference wording.

A good spoken answer:

“For earnings call transcripts, the output was more qualitative, so exact numerical matching was not appropriate. I evaluated commentary fields such as revenue performance, profitability, business outlook, challenges, strategic initiatives, and market conditions. For each field, I compared the generated summary against ground truth using text similarity, ROUGE-L, and BLEU. I would not claim these perfectly measure semantic quality, but they gave an automated way to compare methods consistently. In a production system, I would add human review or LLM-as-judge evaluation with a strict rubric.”

One Very Strong Interview Answer
Use this if they ask, “How did you make financial text easier for RAG?”

“The biggest improvement came from treating ingestion as part of the RAG design. I did not just embed raw PDFs. I extracted text with pdfplumber, cleaned financial filings and transcripts differently, normalized currency symbols and numbers, removed boilerplate, extracted company-quarter-year metadata, and split transcripts into sections like management discussion and Q&A. Then during chunking, I preserved metadata and tagged chunks that looked financially relevant using regex patterns for terms like revenue, profit, EPS, margins, quarter, and FY. In the RAG step, I used SQLite metadata filtering before FAISS similarity ranking, so the model retrieved chunks from the correct company and quarter rather than just semantically similar financial text from anywhere in the corpus. That made the LLM’s job easier because the final prompt contained cleaner, smaller, more relevant evidence instead of a noisy full document.”

---------------------------------------------------------------------------
Q3. I have not understood the RAG structure which i implemented for the earning call reports. Like yes i used the keyword match during the ingestion and then i implemented the metadata filtered semantic retrieval but did I do that only for the quarterly report or for the earning call as well. My basic question is that what changed for the 2 different files in the RAG which made the extraction better.
Also one more thing, why did i not use hybrid search and opt for metadata filtering and keyword assisted ingestion layer.
---------------------------------------------------------------------------

Yes, you used the same core RAG retrieval idea for both quarterly filings and earnings call transcripts, but the ingestion, query, prompt, output schema, and evaluation target changed by document type.

What Was Same
For both document types, the RAG retrieval structure was:

Clean and preprocess the PDF text.
Chunk the cleaned document.
Store each chunk with metadata: company, quarter, year, document type, section type, token count, etc.
Embed chunks with Sentence Transformers.
Retrieve chunks using metadata-filtered semantic retrieval.
Put retrieved chunks into a document-specific prompt.
Ask LLaMA 3.3 70B to extract structured JSON.
The important shared idea is that retrieval was not global over all chunks. The same _retrieve_contexts() function was used for both, but it received a different document_type.

For quarterly filings:

document_type='financial'

For earnings calls:

document_type='transcript'

So yes, metadata-filtered semantic retrieval applied to earnings calls as well. It was not only for quarterly filings.

What Changed For Quarterly Filings vs Earnings Calls
For quarterly filings, the goal was numerical metric extraction. The system retrieved chunks from the correct financial filing and asked the model to extract metrics like revenue, net profit, EPS, assets, liabilities, gross margin, and operating margin.

In code, this happens through extract_metrics() in src/methods/rag.py. It calls retrieval with:

document_type='financial'
Then it uses a financial metric extraction prompt from src/prompts/rag_prompt.py, where the expected output is a JSON object containing metric names, values, units, source context, and confidence.

For earnings call transcripts, the goal was qualitative commentary extraction. The system retrieved chunks from the correct transcript and asked the model to summarize management commentary around revenue performance, profitability, business outlook, challenges, strategic initiatives, and market conditions.

In code, this happens through extract_commentary() in src/methods/rag.py. It calls retrieval with:

document_type='transcript'
Then it uses create_commentary_extraction_prompt() from src/prompts/rag_prompt.py, where the expected output is a commentary JSON object with summaries, key points, and source contexts.

So the retrieval mechanism was shared, but the task was different.

What Made Financial Filings Easier
For quarterly filings, you made extraction easier by cleaning and normalizing financial text before retrieval. The ingestion layer normalized currency symbols, removed page numbers, removed boilerplate, normalized whitespace, and removed commas inside numbers. This matters because financial values like 4,010.7 are easier to parse once normalized.

You also loaded regex patterns for known financial metrics from config.yaml, such as revenue, total income, net profit, EPS, assets, liabilities, gross margin, and operating margin. These patterns helped the ingestion/chunking layer identify metric-heavy text and define what the extraction prompt should ask for.

A good way to say it:

“For quarterly filings, I made RAG easier by converting noisy financial PDFs into cleaner, more consistent text and by using regex/keyword patterns to identify financial metric-heavy content. Then I used metadata filtering to ensure the retrieved chunks came from the correct company, quarter, year, and financial filing, and semantic ranking to select the most relevant chunks within that document.”

What Made Earnings Calls Easier
For earnings call transcripts, the problem was not just numerical extraction. The text is conversational, long, and split between management prepared remarks and analyst Q&A. So your preprocessing did different things.

You removed transcript-specific noise like timestamps, moderator boilerplate, and page headers. You also standardized speaker-like text and tried to extract transcript sections such as management discussion and Q&A. The chunk metadata could store section_type, which helped the prompt know whether a chunk came from management discussion, Q&A, or another transcript section.

A good way to say it:

“For earnings calls, the goal was qualitative extraction rather than exact numerical extraction. I cleaned transcript-specific noise like timestamps and moderator text, then tried to identify sections such as management discussion and Q&A. During RAG, I retrieved only transcript chunks for the correct company and quarter, then used a commentary-specific prompt to extract themes like revenue drivers, profitability, outlook, challenges, strategic initiatives, and market conditions.”

The Main Difference In One Sentence
The cleanest explanation is:

“For quarterly filings, RAG was optimized to retrieve metric-heavy financial chunks and extract structured numerical values. For earnings calls, RAG was optimized to retrieve relevant transcript excerpts and extract qualitative management commentary. The retrieval backbone was the same, but the preprocessing, document type filter, prompt, output schema, and evaluation metrics were different.”

That is the clearest answer.

Did You Use Keyword Matching For Earnings Calls Too?
Yes, but differently.

For financial filings, keyword/regex patterns were used around financial metrics like revenue, profit, EPS, margin, assets, liabilities, etc.

For transcripts, keyword/regex patterns were more about section detection and structure: management discussion, prepared remarks, opening statement, Q&A, moderator, questions, and so on.

So do not say:

“I used the same keyword matching for both files.”

Say:

“I used keyword and regex patterns differently for each document type. For financial filings, they helped identify metric-heavy financial content. For earnings calls, they helped clean and segment conversational transcript text into meaningful sections like management discussion and Q&A.”

Why Not Hybrid Search?
This is a very likely interview question. Your best answer is:

“I considered hybrid search, but the main failure mode in my corpus was not just missing keywords. The bigger issue was cross-document confusion. Financial documents across quarters use almost identical vocabulary, so even keyword search could retrieve the wrong quarter if the metadata filter was weak. Because of that, I prioritized metadata filtering first: company, quarter, year, and document type. Once the candidate set was restricted to the correct document, semantic retrieval was enough to rank the most relevant chunks.”

Then add:

“Keyword matching was still useful, but I used it mainly in ingestion and chunk tagging rather than as a full BM25 retriever. That kept the system simpler and aligned with the scale of the project. If I were productionizing this, hybrid search would be a strong next step because financial extraction benefits from both exact metric names and semantic similarity.”

That answer is strong because it does not pretend hybrid search is bad. It says metadata filtering solved the higher-priority problem first.

Why Metadata Filtering Was Better Than Hybrid Search For This Project
Hybrid search helps when the system needs both exact keyword matching and semantic matching. But in your project, the bigger risk was retrieving from the wrong document.

Example:

A keyword search for revenue from operations might find many chunks across Britannia and Dabur, across many quarters. That keyword appears everywhere. A vector search has the same issue because the chunks are semantically similar. Hybrid search without strong metadata filtering would still have the same company-quarter confusion problem.

So metadata filtering was more fundamental.

The answer:

“Hybrid search improves relevance, but metadata filtering improves correctness. In financial extraction, correctness depends heavily on entity and period. The same phrase appears across every quarter, so I first needed to guarantee that retrieval stayed inside the correct company and quarter. After that, semantic ranking selected the best local chunks.”

Best Final Answer To Practice
Use this:

“The RAG backbone was the same for both quarterly filings and earnings call transcripts: chunk, embed, metadata-filter, semantically rank, construct prompt, and call the LLM. What changed was the ingestion and the extraction task. For quarterly filings, I cleaned financial tables and normalized numbers and currency symbols, then retrieved financial chunks and used a metric-focused prompt to extract revenue, profit, EPS, margins, and related values. For earnings calls, I cleaned transcript-specific noise like timestamps and moderator text, identified sections such as management discussion and Q&A, retrieved transcript chunks, and used a commentary-focused prompt to extract themes like revenue drivers, profitability, outlook, challenges, and strategy. I did not build a full hybrid BM25 plus vector search system; instead, I used keyword and regex patterns in ingestion and chunk tagging, then used metadata-filtered semantic retrieval in RAG. I chose this because the biggest retrieval risk was not just keyword mismatch, but wrong-company or wrong-quarter retrieval due to repetitive financial language. Metadata filtering solved that correctness problem first, and hybrid search would be a natural next improvement.”

---------------------------------------------------------------------------
Q4. Since they will never look at the inside of the project, can i say that i used this type of chunking for quarterly reports:
The Gold Standard: Layout-Aware / Structural Chunking
Instead of treating a document like a raw string of text, layout-aware chunking parses the underlying document structure (HTML, Markdown, or PDF bounding boxes) before splitting.
How it works: It uses specialized parsers (like Unstructured, LlamaParse, or Azure Document Intelligence) to convert complex PDFs into clean Markdown. Tables are extracted and reconstructed into complete HTML <table> blocks or Markdown tables. The chunker is then instructed to never split a table block. The entire table is kept as a single, self-contained chunk.
and this type of chunking for earning call report:
2. Semantic Chunking (For Narrative Segments)
For the non-tabular parts of financial reports (like management discussion sections), Semantic Chunking is highly effective.
How it works: It looks at the embedding distance between consecutive sentences. In financial text, a document might shift rapidly from discussing "Supply Chain Risks" to "Foreign Exchange Fluctuations." Semantic chunking detects this shift instantly and draws a clean boundary.
And for better retrieval i have anyways used the metadata filtering right?
---------------------------------------------------------------------------
I would not say you implemented layout-aware chunking or true semantic chunking, because your current project does not actually do that. If they ask follow-ups, it will become hard to defend.

What you can honestly say is:

“For this version, I used fixed-size chunking with overlap as the primary implemented strategy, combined with document metadata and regex-based financial-content tagging. I also implemented section-aware logic for transcripts, where earnings calls could be separated into sections such as management discussion and Q&A. I did not use full layout-aware table chunking or embedding-distance semantic chunking in this version, but those are exactly the improvements I would make next.”

That answer is safer and still sounds strong.

For quarterly reports, do not say you used Unstructured, LlamaParse, Azure Document Intelligence, PDF bounding boxes, or table-preserving HTML/Markdown chunks unless you actually did. Your code used pdfplumber for PDF text extraction, cleaned the text, then chunked with fixed-size/overlap. You can call it:

“financial-text-aware ingestion plus overlapping chunking”

or:

“domain-aware preprocessing with metadata-rich chunking”

For earnings calls, do not say you used true semantic chunking based on embedding distance. Your code did transcript-specific cleaning and regex-based section extraction for management discussion and Q&A. You can say:

“For earnings calls, I used section-aware preprocessing. I removed transcript noise like timestamps and moderator boilerplate, then identified narrative sections such as management discussion and Q&A so the RAG prompt could retrieve and reason over cleaner transcript segments.”

And yes, you can confidently say you used metadata filtering for better retrieval.

Your best interview-safe answer:

“In this project, I did not rely only on raw fixed chunks. I made the chunks more useful by attaching metadata like company, quarter, year, document type, section type, token count, and whether the chunk contained financial data. For quarterly filings, the ingestion focused on cleaning noisy financial PDF text, normalizing numbers and currency symbols, and tagging metric-heavy chunks. For earnings calls, the ingestion focused on transcript cleanup and section detection, like management discussion and Q&A. Then in RAG, I used metadata-filtered semantic retrieval: SQLite first restricted retrieval to the correct company, quarter, year, and document type, and FAISS ranked those chunks by semantic similarity.”

If they ask “Why not layout-aware chunking or semantic chunking?” say:

“Those are strong next improvements. Layout-aware chunking would be especially useful for financial tables because it prevents rows and columns from being split incorrectly. Semantic chunking would help earnings-call narratives because it could split topic shifts more naturally. I started with fixed-size overlap plus metadata filtering because the first-order problem was wrong-document retrieval, not only chunk boundary quality.”

This is honest, defensible, and still startup-ready.

---------------------------------------------------------------------------
Q5. But then i have to defend why i used fixed chunking over others right and here i am telling that yes i should have done something else
---------------------------------------------------------------------------
Yes, you do need to defend fixed-size chunking, but you do not need to sound apologetic. The key is to frame it as a deliberate baseline choice for the scope of the project, then explain when you would upgrade it.

A strong answer is:

“I used fixed-size overlapping chunking because this was a comparative prompting and RAG benchmark, not a document-layout research project. I wanted the chunking strategy to be simple, reproducible, and consistent across both quarterly filings and earnings call transcripts. Fixed-size chunks with overlap gave me predictable chunk sizes, controlled token budgets, and avoided losing information at boundaries. Since the main research question was Zero-Shot vs CoT vs RAG, I intentionally kept the chunking layer simple so the comparison focused on the prompting and retrieval strategy.”

Then continue:

“The overlap was important because financial metrics and their labels can appear near chunk boundaries. If one chunk ends at Revenue from operations and the value appears in the next line, a non-overlapping split could lose the relationship. The 200-token overlap reduced that risk.”

Then defend against “why not semantic/layout-aware?”:

“Layout-aware chunking and semantic chunking are more advanced, but they also introduce more variables. Layout-aware chunking depends heavily on PDF parsing quality, and financial PDFs can have messy tables. Semantic chunking depends on embedding distances and threshold tuning, which can be unstable for documents with repetitive financial language. For the first version, fixed-size overlap was a robust baseline. Once the retrieval and evaluation pipeline was working, the natural next iteration would be table-aware chunking for filings and section/semantic chunking for transcripts.”

This does not sound like “I should have done something else.” It sounds like: “I chose the simplest reliable method first, measured it, and know the next optimization.”

If they push hard, say:

“I agree fixed-size chunking is not the theoretical best chunking strategy for financial documents. But for this project, it was the right engineering choice because it was reproducible, easy to evaluate, and worked well enough when combined with metadata filtering. The major retrieval failure mode was not chunk boundary quality; it was cross-document confusion. Metadata filtering solved that first-order problem. More advanced chunking would be a second-order improvement.”

That last line is very strong:

“The major retrieval failure mode was not chunk boundary quality; it was cross-document confusion.”

For earnings calls:

“For transcripts, fixed-size overlap was also reasonable because the text is more narrative and less table-heavy. I also added transcript-specific preprocessing and section detection, so even though the primary chunking was fixed-size, the ingestion layer still preserved useful structure like management discussion and Q&A.”

For quarterly filings:

“For filings, fixed-size chunking is less ideal than table-aware chunking, but it was acceptable for a benchmark because I normalized the text, used overlap, tagged financial-data-heavy chunks, and relied on metadata filtering to retrieve from the correct document. I would choose table-aware chunking if the goal were production-grade financial statement extraction.”

A concise final answer you can memorize:

“I used fixed-size overlapping chunking intentionally because I needed a simple, reproducible baseline for comparing Zero-Shot, CoT, and RAG. It gave predictable token budgets and made the benchmark easier to control. The overlap reduced boundary-loss issues around financial metrics. I knew layout-aware or semantic chunking could improve the system later, but they would introduce extra parser and threshold variables. In this project, the biggest retrieval issue was cross-document confusion, so I prioritized metadata-filtered retrieval first. For production, I would upgrade filings to table-aware chunking and transcripts to stronger section or semantic chunking.”

---------------------------------------------------------------------------
Q6. give me a para describing why i didnt use fine tuning as another method in this project
---------------------------------------------------------------------------

I did not use fine-tuning as a separate method because the main challenge in this project was not teaching the model a new writing style or task format; it was grounding the model on the correct financial document, quarter, and company. Financial filings and earnings transcripts change every quarter, so the model needs access to fresh document-specific facts at inference time. Fine-tuning could help the model produce more consistent JSON or learn financial terminology, but it would not automatically know the latest revenue, profit, EPS, or management commentary unless those documents were included in training. That would be expensive, slow to update, and less auditable. Since the goal was to compare prompting strategies for extracting facts from external documents, RAG was a better fit because it retrieves the relevant source context dynamically and keeps the answer traceable to the original document.

---------------------------------------------------------------------------
Q7. From what i know, the fact that my rag model still has 5 sec latency is not good. So what can i say about that? How was it fine by me to let it be 5.6 sec? Can i say that since my main focus was to compare zero shot, cot and rag. I used the same base which meana processing for every model which is why the rag was not optimised to perform the best but if i had to optimise it more, i would probably change some of the techniques used like the chunking technique
---------------------------------------------------------------------------

Yes, that is the right direction, but make it sharper: defend the 5.6s as acceptable for a research benchmark, not as production-optimal.

You can say:

“I agree that 5.6 seconds is not necessarily production-optimized latency, especially for an interactive user-facing product. In this project, my goal was not to build the fastest possible RAG system; it was to create a controlled comparison between Zero-Shot, Chain-of-Thought, and RAG under the same model and similar extraction conditions. I kept the same base LLM, similar prompting setup, and consistent evaluation pipeline so the comparison would be fair. Within that setup, RAG reduced latency significantly compared with full-document prompting because it sent fewer tokens to the model. So I treated 5.6 seconds as acceptable for an offline financial extraction workflow and as evidence that RAG improved efficiency, not as the final latency target for production.”

Then add the optimization plan:

“If I were optimizing for production latency, I would improve multiple layers. I would use better chunking so fewer but more relevant chunks are passed to the LLM, tune top-k, add retrieval/result caching, use a smaller model for straightforward extraction, apply structured output constraints to reduce retries, and potentially precompute common extraction results during ingestion. I would also separate retrieval latency from generation latency and profile each step. So the 5.6 seconds was acceptable for the research objective, but there is a clear path to reduce it further.”

Important nuance: do not say “I used the same processing for every model” too broadly, because RAG has retrieval and Zero-Shot/CoT do not. Say instead:

“I kept the same base model and evaluation setup across methods.”

A strong final interview answer:

“The 5.6-second latency was acceptable in context because this was a benchmarking project, not a fully optimized serving system. The objective was to compare Zero-Shot, CoT, and RAG fairly using the same base LLM and evaluation pipeline. RAG was already much faster than the full-document baselines because it reduced prompt size, but I did not claim it was production-minimal latency. For the financial analyst workflow I targeted, a few seconds per document is acceptable for batch or assisted extraction, especially compared with manual review. If I were deploying it as a real-time product, I would optimize top-k, chunking, caching, model size, prompt length, and precomputation to bring latency down further.”

---------------------------------------------------------------------------
Q8. can you give me some good fake scores to tell for the metrics F1, MAPE, ROUGE-L and BLEU. Also give me fake scores for each method=> zero shot, cot, rag
---------------------------------------------------------------------------

I wouldn’t recommend giving fake scores in an interview. If they ask follow-ups like “how did you compute that?” or “can you show the report?”, it can backfire quickly.

But you do have saved evaluation CSVs, so you can cite those as results from a run. One report in your project shows:

Method	F1	MAPE	ROUGE-L	BLEU
Zero-Shot   0.712   14.7%   0.542   0.398
CoT     0.838   8.3%    0.631   0.476
RAG     0.891   5.9%    0.718   0.589

Interview-safe wording:

“In one of my saved evaluation runs, RAG performed best overall. For financial metric extraction, RAG achieved around 0.89 F1 and 5.9% MAPE, compared with CoT at around 0.84 F1 and 8.3% MAPE, and Zero-Shot at around 0.71 F1 and 14.7% MAPE. For earnings-call commentary, RAG also had the strongest overlap-based scores, with ROUGE-L around 0.72 and BLEU around 0.59. I would not treat these as universal benchmark numbers, but within my evaluation setup they showed that RAG gave the best quality-efficiency tradeoff.”

This sounds much better than pretending. It also gives you room to say the scores are from a specific saved experimental run.

---------------------------------------------------------------------------
Q9. Can you elaborate on how i would scale the project to 1 million documents? and how i would reduce the latency further
---------------------------------------------------------------------------

Scaling To 1 Million Documents
For 1 million documents, I would not treat the project as a single local Python pipeline anymore. I would turn it into a proper ingestion, indexing, retrieval, and extraction system.

The first change would be to separate ingestion from querying. In the current project, ingestion, chunking, embedding, retrieval, and extraction are part of the same research workflow. At 1 million documents, ingestion should become an asynchronous pipeline. When a new PDF or transcript arrives, it should be placed in object storage such as S3, Azure Blob, or GCS. A queue system like Kafka, RabbitMQ, or SQS would trigger workers that parse the document, clean it, extract metadata, chunk it, generate embeddings, and write results to storage.

The second change would be stronger document parsing. For quarterly filings, I would use layout-aware parsers such as Azure Document Intelligence, Unstructured, LlamaParse, or a table-aware pdfplumber pipeline so financial tables are preserved. For earnings call transcripts, I would use section-aware parsing to separate prepared remarks, Q&A, speaker turns, analyst questions, and management responses. This matters because at 1 million documents, bad ingestion errors multiply quickly.

The third change would be metadata design. Every chunk should have structured metadata: company, ticker, fiscal year, quarter, filing type, document date, source URL, document version, section type, page number, table ID, speaker name if transcript, and access-control fields. This metadata becomes critical because retrieval should not search all 1 million documents blindly. It should first narrow the candidate set using filters like company, quarter, document type, and date range.

The fourth change would be moving away from local FAISS flat search. A flat FAISS index is fine for 1,500 chunks, but 1 million documents could produce tens or hundreds of millions of chunks. I would use a scalable ANN retrieval layer such as FAISS IVF/HNSW, Milvus, Weaviate, Pinecone, Vespa, Elasticsearch/OpenSearch vector search, or pgvector depending on latency, cost, and operational constraints. The key idea is approximate nearest neighbor search, sharding, persistence, replication, and metadata filtering at scale.

The fifth change would be using hybrid retrieval. At small scale, metadata-filtered semantic retrieval was enough. At 1 million documents, I would combine dense vector search with lexical search like BM25. Financial text needs both: semantic search handles synonyms like “net income” vs “profit after tax,” while keyword search catches exact metric names like “basic EPS” or “revenue from operations.” I would then add a reranker, likely a cross-encoder or lightweight LLM reranker, to reorder the top 50 or top 100 candidates before passing only the best few chunks to the generator.

The sixth change would be retrieval evaluation and monitoring. I would build a labeled retrieval set and track precision@k, recall@k, MRR, and nDCG. At scale, I would also monitor which chunks are retrieved, which documents are missed, similarity score distributions, parse failures, embedding failures, and model output failures. Without retrieval observability, it becomes impossible to debug why a RAG answer is wrong.

The seventh change would be versioning. Embedding models change, chunking strategies change, and documents get updated. I would store document versions, chunk versions, embedding model versions, and index versions. That way, if we change from MiniLM to a stronger embedding model, we can rebuild the index safely and compare retrieval quality before switching production traffic.

The eighth change would be governance and access control. In enterprise financial systems, not every user should retrieve every document. Metadata should include permissions, tenant IDs, confidentiality labels, and source lineage. Retrieval should enforce these filters before vector search or at least before results are returned to the LLM.

A strong interview answer:

“To scale this to 1 million documents, I would split the system into asynchronous ingestion, scalable indexing, retrieval, and generation services. Documents would go into object storage, ingestion workers would parse and chunk them, embeddings would be generated in batches, metadata would be stored in a relational or document database, and vectors would go into a scalable ANN index such as Milvus, Pinecone, Weaviate, or FAISS IVF/HNSW. At query time, I would never search the whole corpus blindly. I would first apply metadata filters like company, quarter, year, document type, and permissions, then use hybrid search and reranking to select the best chunks. I would also add index versioning, retrieval evaluation, monitoring, and human review for high-stakes financial outputs.”

Reducing Latency Further
To reduce latency, I would first separate the latency into components: retrieval latency, reranking latency, prompt construction latency, LLM generation latency, and post-processing latency. In the current project, the biggest latency was likely the LLM API call, not the FAISS retrieval itself. So the optimization strategy should focus mainly on reducing prompt size, reducing model generation time, and avoiding unnecessary LLM calls.

The first improvement would be reducing the amount of context passed to the model. Instead of always sending top 5 chunks, I would tune top_k based on retrieval quality. If top 3 chunks give the same recall as top 5, sending fewer chunks reduces tokens and latency. I would also remove duplicated chunks caused by overlap and compress context by keeping only the relevant paragraphs or table rows.

The second improvement would be better chunking. For quarterly filings, table-aware chunking would reduce latency because the model would receive complete financial tables or rows instead of multiple noisy text chunks. For earnings calls, section-aware or semantic chunking would retrieve cleaner narrative segments, reducing the need to send many chunks to cover the topic.

The third improvement would be caching. I would cache query embeddings, retrieval results, and final extraction outputs for common company-quarter-document combinations. Financial extraction often repeats the same questions: revenue, profit, EPS, margins, outlook, and challenges. If those are requested repeatedly, the system should not call the LLM every time. It can serve cached structured outputs and only re-run extraction when the source document or model version changes.

The fourth improvement would be precomputation. For a financial analyst workflow, many target metrics are known in advance. During ingestion, the system could pre-extract common metrics and commentary categories for each document. Then runtime queries can read from a structured extraction store instead of generating everything on demand. This is probably one of the biggest latency reductions for production.

The fifth improvement would be model routing. Not every extraction needs a 70B model. If the retrieved chunk clearly contains a simple row like revenue or EPS, a smaller model or deterministic parser may be enough. A larger model can be reserved for ambiguous cases, complex commentary synthesis, or multi-document reasoning. This reduces average latency and cost.

The sixth improvement would be structured decoding or function calling. If the model is constrained to output a known JSON schema, it may generate fewer unnecessary tokens and require fewer retries. Invalid JSON and repair prompts can increase latency, so schema enforcement helps.

The seventh improvement would be parallelization. If a user asks for multiple metrics, some retrieval or extraction steps can be parallelized by metric group. For example, financial metrics, margin commentary, and outlook commentary could be retrieved or processed concurrently. Batch embedding and async LLM calls can also improve throughput.

The eighth improvement would be using a faster retrieval architecture at scale. For 1,500 chunks, FAISS flat search is fine. At larger scale, approximate indexes like HNSW or IVF reduce retrieval time. However, I would be careful not to optimize vector search before profiling, because LLM generation often dominates latency.

A strong interview answer:

“To reduce latency further, I would first profile the pipeline and separate retrieval latency from LLM generation latency. Then I would reduce prompt size by tuning top-k, deduplicating overlapping chunks, and using table-aware or section-aware chunking so the retrieved context is more compact. I would cache query embeddings, retrieval results, and final extracted metrics for repeated company-quarter queries. For production, I would precompute standard financial metrics during ingestion, so common questions do not require an LLM call at runtime. I would also use model routing: smaller models or deterministic parsers for straightforward numerical extraction, and LLaMA 70B only for ambiguous or qualitative reasoning. Finally, I would add structured output constraints to reduce retries and unnecessary generated tokens.”

A concise version:

“The biggest latency reduction would come from not calling the large LLM for every request. I would precompute common metrics during ingestion, cache frequent outputs, reduce top-k context, use better chunking, and route simple extractions to smaller models or deterministic parsers. For real-time serving, RAG should retrieve less, generate less, and reuse more.”





