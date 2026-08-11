# Document-Grounded AI Information Assistant

A Streamlit-based conversational assistant that combines query decomposition, LLM tool routing, hybrid document retrieval, FAQ matching, CrossEncoder reranking, web fallback, and LLM-based response generation.

## Overview

This project implements a retrieval-augmented conversational workflow for answering information queries from a local document collection and FAQ data. Instead of sending every question directly to an LLM, the application first processes the query, selects an appropriate tool, retrieves relevant source content, and then generates the final response from the resulting context.

The main implementation is divided between `app.py` and `llm.py`. The Streamlit application manages the chat interface and response streaming, while `llm.py` contains query processing, document loading, vector storage, retrieval, reranking, tool routing, web search, and final answer generation.

## Key Features

- Streamlit chat interface with persistent session state.
- Query decomposition for complex or multi-intent questions.
- LLM-based routing between general conversation, document retrieval, and web search.
- Hybrid retrieval using BM25, dense similarity, and MMR.
- FAQ retrieval using question similarity.
- Special routing for teacher/professor-related queries.
- Parallel execution of the LLM, ensemble, and FAQ retrieval paths.
- CrossEncoder-based document reranking.
- Persistent Chroma vector storage.
- Ollama embedding generation with `nomic-embed-text`.
- LLM response generation through `ChatOllama`.
- Web-search fallback with `DDGS`.
- HTML text extraction using BeautifulSoup.
- Streaming final responses in the Streamlit UI.
- Hindi, English, and Hinglish response handling.

## System Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Streamlit UI]
    B --> C[Query Decomposition]
    C --> D[LLM Tool Router]

    D --> E[General Query]
    D --> F[Document Retrieval]
    D --> G[Web Search]

    F --> H[LLM Document Selection]
    F --> I[BM25 Retrieval]
    F --> J[Dense Similarity]
    F --> K[MMR Retrieval]
    F --> L[FAQ Retrieval]

    H --> M[Unique Candidate Documents]
    I --> M
    J --> M
    K --> M
    L --> M

    M --> N[CrossEncoder Reranking]
    N --> O[Original Document Content]
    O --> P[Final Context]

    G --> P
    E --> P

    P --> Q[Final LLM]
    Q --> R[Streaming Response]
    R --> B
```

## End-to-End Workflow

### 1. Data Collection

The application loads its local knowledge sources when `llm.py` is initialized.

For every file in the document directory, the application creates a LangChain `Document`. It also loads:

- The document name.
- A domain file associated with the document.
- A summary file associated with the document.
- The complete original document content.

The loaded document metadata contains the source, ID, name, original content, and domain.

FAQ information is loaded from JSON files in the FAQ directory. A separate local contact-information text file is also loaded and later supplied to the final response prompt.

### 2. Preprocessing

The user-query preprocessing pipeline is implemented by `clean_queries()`.

It:

1. Removes surrounding whitespace.
2. Handles an `IRRELEVANT` result from query decomposition.
3. Removes empty lines.
4. Filters common unwanted response prefixes.
5. Limits the result to three queries.
6. Converts `%` to `percent`.
7. Removes characters outside the configured regular-expression character set.
8. Converts the query to lowercase.
9. Normalizes repeated whitespace.

The decomposition prompt also instructs the LLM to preserve context when splitting a complex query and to return formal-English subqueries.

## Data Collection Technique

### Local Document Collection

The primary knowledge source is a local file collection. The application reads document files directly from the configured document directory using Python file operations.

For each document, three pieces of information are combined:

```text
Document file
    ├── Domain information
    ├── Summary information
    └── Original content
```

The summary is stored as the `Document.page_content`, while the complete source document is preserved in `metadata["original_content"]`.

This separation is important because summaries are used during document selection, while original content is later recovered for final answer generation.

### FAQ Collection

FAQ data is loaded from JSON files using `json.load()`. Each FAQ entry provides a question and an associated document name.

### Collection Pipeline

```mermaid
flowchart LR
    A[Local Documents] --> B[Read Document]
    B --> C[Read Domain]
    B --> D[Read Summary]
    B --> E[Read Original Content]

    C --> F[Document Metadata]
    D --> F
    E --> F

    F --> G[LangChain Documents]
    G --> H[Chroma Vector Store]

    I[FAQ JSON] --> J[FAQ Data]
```

### Advantages

- Simple file-based ingestion.
- Domain and summary information can guide document selection.
- Original source content is preserved for answer generation.
- FAQ data remains easy to edit as structured JSON.

### Disadvantages

- The application depends on the expected local file and directory structure.
- Updating source information requires updating the local files.
- Retrieval quality depends on the quality of the stored document content, summaries, and domains.

## Chunking Technique

The repository's ingestion pipeline does not apply a text-splitting operation before adding the loaded documents to Chroma.

The vector store receives the `all_docs` collection directly:

```python
if not vector_store_model.get()['ids']:
    vector_store_model.add_documents(all_docs)
```

Therefore, the retrieval unit is the loaded `Document`, rather than a separately generated fixed-size text chunk.

The implementation preserves the complete original source content in document metadata and retrieves that content after reranking.

This approach keeps the ingestion pipeline straightforward and avoids an additional document-splitting stage. Its trade-off is that retrieval granularity is tied to the size and organization of the source documents.

## Embedding and Vector Storage

The project uses Ollama embeddings:

```python
OllamaEmbeddings(
    model="nomic-embed-text"
)
```

The embeddings are connected to a Chroma vector store configured with persistent storage.

```mermaid
flowchart LR
    A[Loaded Documents] --> B[nomic-embed-text]
    B --> C[Chroma]
    C --> D[Persistent Vector Store]
```

The Chroma collection is initialized with the configured embedding function, persistent directory, and collection name. If the collection has no IDs, the loaded documents are added to it.

## Retrieval Technique

The retrieval pipeline combines three main retrieval paths and a separate FAQ path.

### LLM-Based Document Selection

The LLM receives the available document names, domains, summaries, and the query. It is instructed to select only documents that have a direct relationship with the query and to return at most two documents.

The implementation uses structured Pydantic output models for the selected document names.

### BM25 Retrieval

A `BM25Retriever` is created from the loaded documents.

```python
sparse_retriever = BM25Retriever.from_documents(all_docs)
sparse_retriever.k = 2
```

This provides lexical retrieval based on the document content.

### Dense Similarity Retrieval

Chroma is used as a dense similarity retriever with:

```text
k = 1
```

The configured Ollama embedding model supplies the vector representation.

### MMR Retrieval

A second Chroma retriever uses Maximal Marginal Relevance:

```text
k = 1
fetch_k = 20
lambda_mult = 0.5
```

### Ensemble Retrieval

The three retrieval methods are combined using `EnsembleRetriever`.

| Retriever | Weight |
|---|---:|
| BM25 | 0.6 |
| Dense similarity | 0.2 |
| Dense MMR | 0.2 |

### FAQ Retrieval

FAQ retrieval uses `SequenceMatcher` to compare the user's query with stored FAQ questions.

The implementation keeps the two strongest matches and applies a similarity threshold of `0.2`.

Teacher/professor-related keywords trigger a direct selection of the corresponding teacher and coordinator documents.

### Parallel Retrieval

The LLM retrieval, ensemble retrieval, and FAQ retrieval functions are executed concurrently with `asyncio.gather()`.

The combined results are deduplicated while preserving this priority:

```text
LLM selection → Ensemble retrieval → FAQ retrieval
```

## Reranking

Candidate documents are reranked using:

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

The CrossEncoder receives pairs consisting of the user query and candidate document content.

The resulting scores are converted with a sigmoid function, sorted in descending order, and limited to the top two candidates whose probability is greater than `0.2`.

```mermaid
flowchart TD
    A[Retrieved Candidates] --> B[Query + Document Pairs]
    B --> C[CrossEncoder]
    C --> D[Raw Scores]
    D --> E[Sigmoid]
    E --> F[Sorted Scores]
    F --> G[Top Relevant Documents]
```

After reranking, the system retrieves `original_content` from Chroma metadata and combines the selected source content into the final context.

## Retrieval Advantages and Disadvantages

| Technique | Advantages | Disadvantages |
|---|---|---|
| LLM document selection | Uses document domain and summary information to select directly relevant files | Requires an additional LLM operation |
| BM25 | Provides lexical matching | Depends on term overlap |
| Dense similarity | Provides semantic retrieval | Depends on embedding quality |
| MMR | Adds diversity to dense retrieval | Requires additional retrieval configuration |
| Ensemble retrieval | Combines multiple retrieval signals | More complex than a single retriever |
| FAQ matching | Handles predefined frequently asked questions | Depends on similarity between query and stored FAQ wording |
| CrossEncoder reranking | Reorders candidates using query-document interaction | Adds model inference cost |

## Query-to-Response Flow

```mermaid
flowchart TD
    A[User Query]
    --> B[Query Decomposition]
    --> C[Tool Router]

    C --> D[Document Retrieval]
    C --> E[General Query]
    C --> F[Web Search]

    D --> G[Parallel Retrieval]
    G --> H[Candidate Documents]
    H --> I[CrossEncoder Reranking]
    I --> J[Original Content]

    D --> K{No Documents?}
    K -->|Yes| F
    K -->|No| J

    E --> L[Tool Result]
    F --> L
    J --> L

    L --> M[Final Context]
    M --> N[Final LLM]
    N --> O[Streamed Answer]
```

## Web Search Fallback

The application provides a web-search tool for queries that require information outside the local document collection or when local retrieval fails.

The implementation:

1. Builds a search query.
2. Requests up to five search results through `DDGS`.
3. Collects result URLs.
4. Sends HTTP requests with a browser-style User-Agent.
5. Extracts page text using BeautifulSoup.
6. Combines the extracted content.
7. Supplies the result to the downstream response pipeline.

If document retrieval returns `NO_DOCS_FOUND`, the pipeline can invoke the web-search fallback.

## LLM and Response Generation

The active LLM is configured through `ChatOllama` with:

```text
Model: gpt-oss:120b
Temperature: 0.8
Base URL: https://api.ollama.com
```

Authorization is supplied through the `API_KEY` environment variable.

The application uses the LLM at multiple stages:

- Query decomposition.
- Document selection.
- Tool routing.
- Final answer generation.

The final prompt receives the original user query, interaction history, and the collected sub-query results.

The final response is generated as a stream and displayed incrementally by the Streamlit application.

## Project Structure

```text
bot-v4.0/
├── app.py
├── llm.py
├── requirements.txt
├── .env.example
├── .gitignore
├── Document data
└── FAQ data
```

The repository also creates/uses a persistent vector-store directory at runtime.

### Important Files

| File / Component | Purpose |
|---|---|
| `app.py` | Streamlit interface, session state, chat history, and streamed response display |
| `llm.py` | Data loading, embeddings, vector storage, retrieval, reranking, routing, web fallback, and final generation |
| `requirements.txt` | Python dependency specification |
| `.env.example` | Environment-variable template |
| `.gitignore` | Git ignore configuration |
| Document data | Source information used by document retrieval |
| FAQ data | Structured frequently asked questions |
| Contact-information file | Contact information supplied to the final prompt |

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application implementation |
| Streamlit | Conversational interface |
| LangChain | LLM and retrieval orchestration |
| Chroma | Vector storage |
| Ollama | Embeddings and LLM interface |
| `nomic-embed-text` | Embedding model |
| `gpt-oss:120b` | Active generation model |
| BM25 | Sparse retrieval |
| MMR | Dense retrieval strategy |
| Sentence Transformers | CrossEncoder reranking |
| BeautifulSoup | Web-page text extraction |
| DDGS | Web search |
| Pydantic | Structured LLM output |
| NumPy | Reranking score transformation |
| `nest_asyncio` | Async event-loop handling |

## Installation

Create a Python virtual environment and install the dependencies listed in `requirements.txt`:

```bash
python -m venv venv
```

Activate the environment and run:

```bash
pip install -r requirements.txt
```

The application requires the repository's document data, FAQ data, and contact-information file to be present in their expected locations.

## Configuration

The repository provides an environment template containing:

```env
API_KEY=your_api_key
```

The application reads this value using `python-dotenv` and sends it as a Bearer token when initializing the configured Ollama client.

Keep real credentials outside source control.

## Usage

Start the Streamlit application with:

```bash
streamlit run app.py
```

The interface accepts questions through the chat input. The query is processed by the RAG pipeline and the final response is streamed into the conversation.

## Performance Considerations

The implementation uses several model and retrieval stages:

- Query decomposition may require an LLM call.
- Three retrieval paths execute concurrently.
- CrossEncoder reranking introduces an additional model inference stage.
- Dense retrieval uses vector embeddings.
- Web fallback can request multiple external pages.
- Final generation is streamed from the configured LLM.

No benchmark results are included in the repository.

## Security Considerations

The active LLM authorization value is obtained from the `API_KEY` environment variable rather than being supplied directly as a literal credential in the model configuration.

Operationally, the API key should be kept private and should not be committed to source control.

The web-search fallback retrieves content from external pages, so external content becomes part of the retrieval/generation pipeline.

## Advantages

- Combines sparse and dense retrieval techniques.
- Uses MMR in addition to standard similarity search.
- Adds an LLM-based document-selection stage.
- Uses FAQ-specific retrieval.
- Executes multiple retrieval paths in parallel.
- Applies CrossEncoder reranking before final context construction.
- Preserves original document content for final responses.
- Provides a web-search fallback.
- Supports streaming responses through the Streamlit interface.
- Maintains conversation state through Streamlit session state.

## Limitations

- The document ingestion pipeline operates on loaded documents rather than an explicit fixed-size chunking stage.
- Local source data must remain available in the expected structure.
- The system depends on the configured embedding and generation models.
- Hybrid retrieval introduces more processing stages than a single retriever.
- CrossEncoder reranking adds additional computation.
- FAQ matching depends on similarity between user wording and stored FAQ questions.
- Web fallback depends on external search results and successful page extraction.
- No quantitative benchmark or retrieval evaluation is included.

## Potential Future Improvements

- Introduce explicit document chunking for large source files.
- Evaluate different chunk sizes and overlap strategies.
- Add automated source-data refresh and vector-store reindexing.
- Add retrieval-quality evaluation.
- Add automated tests for query decomposition, routing, retrieval, reranking, and fallback.
- Add monitoring for retrieval, model, and web-search latency.
- Add stronger validation of externally retrieved web content.

## Advantages vs. Disadvantages Summary

| Component | Advantages | Disadvantages |
|---|---|---|
| Data collection | Simple local-file ingestion and metadata construction | Requires maintained source files |
| Preprocessing | Lightweight query normalization | Query cleaning is rule-based |
| Document representation | Preserves original source content | Retrieval unit is document-level |
| Embedding | Enables semantic vector retrieval | Requires the configured embedding service/model |
| Retrieval | Multiple complementary retrieval strategies | More complex pipeline |
| Reranking | Refines candidate ordering | Additional model inference |
| FAQ retrieval | Useful for known recurring questions | Similarity depends on stored FAQ wording |
| Web fallback | Provides an external information path | Depends on external search and page availability |
| Generation | Produces a conversational final response | Depends on the configured LLM |

## Conclusion

This project implements a document-grounded conversational assistant around a multi-stage retrieval and generation pipeline. Local documents and FAQ data are loaded into the application, document metadata is constructed, embeddings are stored in Chroma, and user queries are processed through decomposition and tool routing.

The document-retrieval path combines LLM-based document selection, BM25, dense similarity, MMR, FAQ matching, parallel retrieval, and CrossEncoder reranking. The highest-ranked source documents are then used to recover original content for final context construction. When local retrieval does not provide an answer, the system can use web search as a fallback.

The final answer is generated through the configured Ollama LLM and streamed through the Streamlit interface. The implementation therefore combines structured local knowledge retrieval with model-based reasoning and an external-search fallback while keeping the overall workflow centered on retrieved information.
