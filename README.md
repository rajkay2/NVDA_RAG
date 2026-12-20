# NVIDIA filing research with retrieval-augmented generation (RAG)

## Executive summary

This project uses NVIDIA’s delayed quarterly filing to explore how reliably a research assistant can find and cite financial evidence. Readers can ask why the filing was delayed, trace business relationships across companies and check what information was available on a given date. A separate dashboard explores two quarters of stock return scenarios for CRWV, NBIS, APLD and IREN. Those scenarios do not establish how much the delay affected prices.

The assistant searches 683 passages from six documents. On 12 test questions without company or filing filters, combining dense search with BM25 keyword search placed the target passage in the top three **10 times**, compared with **7** for dense search alone. With both filters supplied, dense search and hybrid search with MiniLM reranking each found **all 12** targets.

Finding a relevant passage is only the first step. In a separate review, all 10 generated claims had traceable citations, but only 5 had full support in the cited passage. The notebooks show how to check each claim against its source and when the assistant should decline to answer.

## Quick links

**[Start here with Notebook 00](notebooks/00_START_HERE.ipynb)** to ask a question about the filings, check its source page and compare four search methods. The first walkthrough runs locally without an OpenAI key.

1. [Watch the one-minute RAG demo](output/media/RAG_patterns.mp4) or [view the slides](output/media/RAG_patterns.pptx).
2. [Explore the dashboard](output/research/dashboard.html) in a browser. Keep the HTML in its original folder for PDF links. The dashboard illustrates the Q1 and Q2 2027 scenarios for CRWV, NBIS, APLD and IREN.
3. Run [Notebook 00](notebooks/00_START_HERE.ipynb) using the instructions below. Try the Polaris Forge question and look for **400 MW** on page 6 of Applied Digital’s 10-K.
4. Follow **03–09** for the RAG pipeline, then **14** for hybrid search and reranking. Finish with **10–13** for the financial application. All 14 notebooks are linked in Notebook 00.

[System architecture](#system-architecture) · [Advanced RAG](#advanced-rag-architecture) · [Data architecture](#data-architecture)

### Open the question playground

For a fresh checkout, use PowerShell with Git, Python 3.12 and uv. The repository includes the extracted passages. Build the local Chroma index once after cloning. If you already have a working local index and environment, run only the last command.

```powershell
git clone https://github.com/rajkay2/NVDA_RAG.git
Set-Location NVDA_RAG
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
$env:RAG_MODE = "local"
.\.venv\Scripts\python.exe -c "import research as r; r.vectors(r.read('chunks.json')); print(r.index())"
.\.venv\Scripts\python.exe -m jupyterlab notebooks/00_START_HERE.ipynb
```

Choose **Run → Run All Cells** in a fresh Python kernel. The notebook checks the local snapshot and explains how to rebuild a missing index. For optional cross-encoder reranking, run `.\.venv\Scripts\python.exe reranker.py` once, then restart the kernel and rerun the notebook. The [live dashboard](#start-live-qa) offers a separate way to ask questions.

## Architecture

### System architecture

The notebooks prepare the document index and dashboard. Live Q&A uses the full index through the optional local server. The standalone HTML page searches six saved excerpts.

```mermaid
flowchart TD
    P["SEC filings and<br/>company updates"] --> L["LangChain splits pages<br/>into 683 passages"]
    L --> V["OpenAI embeddings<br/>or local TF-IDF"]
    V --> C[("ChromaDB<br/>Passages and metadata")]
    Q["Question from a notebook<br/>or the local server"] --> R["Filter and rank<br/>eligible passages"]
    C --> R
    C --> F["Partner outlook<br/>with filing citations"]
    M["Market prices and<br/>scenario assumptions"] --> F
    R --> A["Cited OpenAI answer<br/>or local excerpts"]
    F --> D["HTML dashboard<br/>Q1 and Q2 scenarios"]
    class P,Q,M source
    class C store
    class A,D result
    classDef default fill:#F0F5FA,stroke:#668197,color:#102F42
    classDef source fill:#DDF5EF,stroke:#08796B,color:#104F49
    classDef store fill:#14374C,stroke:#14374C,color:#FFFFFF
    classDef result fill:#006D64,stroke:#00564E,color:#FFFFFF
```

[Download the system architecture PNG](systemdesign/system.png) · [Mermaid source](systemdesign/system.mmd)

### Advanced RAG architecture

This path shows hybrid retrieval for one issuer. The two searches can also run independently. In OpenAI mode the model generates claims with sentence references. If the evidence falls short, it can decline to answer.

```mermaid
flowchart TD
    Q["Question and filters"] --> F["Match issuer, type and date"]
    F --> V["Vector search<br/>OpenAI or TF-IDF"]
    F --> B["BM25 keyword search<br/>Eligible passages only"]
    V --> H["Reciprocal rank fusion<br/>Merge by passage ID"]
    B --> H
    H -->|rerank| X["MiniLM cross-encoder<br/>Score up to 12 pairs"]
    H -->|hybrid| K["Select the top passages"]
    X --> K
    K --> E["Local mode<br/>Show source excerpts"]
    K --> G["OpenAI mode<br/>Generate and check citations"]
    class Q source
    class H,X store
    class E,G result
    classDef default fill:#F0F5FA,stroke:#668197,color:#102F42
    classDef source fill:#DDF5EF,stroke:#08796B,color:#104F49
    classDef store fill:#14374C,stroke:#14374C,color:#FFFFFF
    classDef result fill:#006D64,stroke:#00564E,color:#FFFFFF
```

[Download the advanced RAG architecture PNG](systemdesign/advanced-rag.png) · [Mermaid source](systemdesign/advanced-rag.mmd)

### Data architecture

Filing excerpts provide context for the partner outlook. Historical sensitivities and the assumed QQQ and NVIDIA returns determine the modeled returns. No price movement is attributed to a specific filing.

```mermaid
flowchart TD
    P["Six source PDFs<br/>256 pages"] --> T["pages.json<br/>chunks.json"]
    T --> C[("ChromaDB<br/>Vectors and metadata")]
    C --> E["Selected passages<br/>and PDF page references"]
    M["Daily price files<br/>Eight tickers"] --> S[("SQLite<br/>market.sqlite")]
    S --> B["QQQ and NVIDIA<br/>return sensitivities"]
    A["Quarterly assumptions<br/>scenarios.json"] --> R["Modeled returns<br/>Q1 and Q2 of 2027"]
    B --> R
    E --> O["Partner outlook<br/>JSON and CSV"]
    R --> O
    O --> D["Dashboard<br/>Sources, prices, scenarios"]
    S -->|adjusted prices| D
    class P,M,A source
    class C,S store
    class O,D result
    classDef default fill:#F0F5FA,stroke:#668197,color:#102F42
    classDef source fill:#DDF5EF,stroke:#08796B,color:#104F49
    classDef store fill:#14374C,stroke:#14374C,color:#FFFFFF
    classDef result fill:#006D64,stroke:#00564E,color:#FFFFFF
```

[Download the data architecture PNG](systemdesign/data.png) · [Mermaid source](systemdesign/data.mmd)

## Explore the dashboard

- Select Q1 or Q2, choose a preset and move the QQQ and NVDA sliders. Change the lookback to see how the historical slopes affect the comparison. Reset restores the current quarter. Interactive inputs stay in the browser and leave the saved rows unchanged.
- Choose a partner and start date under Price history. Move the pointer or session slider to inspect indexed prices. Risk charts show annualized volatility and historical forecast errors.
- The standalone page searches the six selected excerpts by keyword. For the full collection, use the optional server below. The date selector filters the evidence by publication day. The research cutoff is December 20, 2026.

### Start live Q&A

For offline excerpts use the local index above and run `.\.venv\Scripts\python.exe serve_dashboard.py` with RAG_MODE set to local. For OpenAI answers on a fresh clone, first configure your API key as described under [Data and modes](#data-and-modes), set RAG_MODE to openai and run `.\.venv\Scripts\python.exe run.py 5 6` to build the separate index and query cache. OpenAI requests incur charges. Then start the server in PowerShell.

```powershell
$env:RAG_MODE = "openai"
.\.venv\Scripts\python.exe serve_dashboard.py
```

Open [the local dashboard](http://127.0.0.1:8765/) and select **Ask the filings**. Use Ctrl+C in that PowerShell window to stop the server. Use `local` for offline Chroma excerpts. The server binds to loopback only. Keep it on a trusted computer. OpenAI mode submits the question and selected public passages to the API and may incur charges. The key stays in Python. The server reads the last exported dashboard, and the mode controls live Q&A.

Try asking “What total capacity do the CoreWeave leases cover at Polaris Forge 1?” with APLD selected. Inspect the PDF before relying on any generated statement. The Q&A tool searches the documents. The scenario controls perform the financial calculations separately.

### Hybrid search and MiniLM reranking

[Notebook 14](notebooks/14_hybrid_retrieval.ipynb) compares four retrieval strategies on the same questions as Notebook 07. Run it separately after 05 and 06. The following commands use the existing OpenAI index and cached query vectors. Once the OpenAI index and query cache exist, Notebook 14 runs offline.

```powershell
$env:RAG_MODE = "openai"
.\.venv\Scripts\python.exe reranker.py
.\.venv\Scripts\python.exe run.py 14 14
.\.venv\Scripts\python.exe serve_dashboard.py --strategy rerank
```

The setup command downloads the pinned [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) and tokenizer into models/ if missing and verifies SHA-256 hashes. The quantized ONNX model runs locally on an AVX2 CPU. It processes up to 512 tokens per question and passage pair. Long passages may be truncated for scoring. Citations retain the original passage.

Use `--strategy dense` for the existing vector search with MMR in live Q&A, `bm25` for keyword search, `hybrid` for reciprocal rank fusion or `rerank` for hybrid search followed by MiniLM. The first three work without model setup. The default remains dense. In local mode the vector component uses TF-IDF. The standalone HTML search and forecast calculations are unchanged.

Both search branches use the same Chroma collection and restrict candidates by issuer, filing type and publication cutoff before ranking. BM25 computes term statistics on those eligible passages. Fusion combines up to 12 hits per branch by chunk ID. MiniLM then scores the first 12 fused candidates per route before selecting the final passages. Scores have different scales across strategies and should not be treated as probabilities.

```python
import retrieval
import grounded

question = "How many megawatts did the tenant reserve across the Polaris Forge agreements?"
docs = retrieval.retrieve(question, ticker="APLD", kind="10-K", strategy="hybrid")
answer = grounded.ask(question, routes=[("APLD", "10-K")], strategy="rerank")
```

#### Saved OpenAI benchmark

Each cell shows the number of questions with a matching passage in the first three results and the mean reciprocal rank at three. A match requires the expected file, page and phrase.

| Strategy | All documents | Known ticker and filing type |
|---|---|---|
| Dense cosine | 7/12 (0.500) | 12/12 (0.958) |
| BM25 | 9/12 (0.694) | 11/12 (0.875) |
| Hybrid | 10/12 (0.778) | 11/12 (0.917) |
| Hybrid with MiniLM | 10/12 (0.625) | 12/12 (0.847) |

MiniLM recovered the filtered Polaris Forge paraphrase that hybrid search missed. It also moved some correct passages lower. These six questions and six paraphrases are a small diagnostic set. The [summary](output/research/openai/hybrid_summary.csv) and [individual rankings](output/research/openai/hybrid_trials.csv) measure retrieval only. The earlier claim reviews apply to the original answers.

## Run on Windows

Start PowerShell in NVDA_RAG. The existing Python 3.12 environment contains the project dependencies.

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Choose the project interpreter. Notebooks 01–02 are the original PDF exercises. The pipeline starts independently at 03 and writes its checkpoints under output/research. Use fresh kernels in sequence, especially when switching embedding modes.

```powershell
.\.venv\Scripts\python.exe run.py 3 13
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On a new machine, create a Python 3.12 virtual environment with `uv venv --python 3.12 .venv` and install with `uv pip install --python .venv -r requirements.txt`. The full Windows environment snapshot is in requirements-lock.txt. The optional tests/browser_check.py requires Playwright and Chrome.

## Notebook map

| Stage | Work | Result |
|---|---|---|
| [00](notebooks/00_START_HERE.ipynb) | Check setup, ask questions and compare rankings | Local playground and learning path |
| 01–02 | Load six public PDF documents | Original exercises with citations |
| 03–04 | Clean pages and compare chunk lengths | pages.json and chunks.json |
| 05–06 | Encode text and persist one Chroma collection per active mode | local/chroma or openai/chroma |
| 07–09 | Compare retrieval strategies, generate cited answers and audit the claims | retrieval_summary.csv, rag_answers.json, evaluation_summary.json |
| 10–11 | Build SQLite and estimate sensitivities | market.sqlite, factors.csv and backtest.csv |
| 12–13 | Combine document references with conditional scenarios and explore the interactive report | outlook.json, outlook.csv, scenario_components.csv and dashboard.html |
| 14 | Compare vector search, BM25, reciprocal rank fusion and cross-encoder reranking | hybrid_trials.csv and hybrid_summary.csv |

## Data and modes

- Keep NVIDIA PDFs in output/pdf and partner documents in output/pdf/partners. Update filings.json or partner_filings.json manually, matching the existing fields. Run from 03 after changing documents. The supplied tests expect the original 256-page fixture.
- Default local mode uses TF-IDF lexical vectors, excerpt retrieval and authored watchlists. No API calls are needed with the included price snapshot. The local text vocabulary spans all indexed documents, so historical date filters limit the passages returned but are insufficient for strict point-in-time model training.
- For OpenAI, set OPENAI_API_KEY in the project .env file or in the process environment. The process environment takes precedence. Only OpenAI mode reads the key. In PowerShell set `$env:RAG_MODE = "openai"` and run `.\.venv\Scripts\python.exe run.py 5 13`. This sends chunks, questions and selected excerpts to OpenAI and incurs charges. The default chat model is gpt-4.1-mini, configurable with OPENAI_MODEL. Do not commit keys. Return to local mode with `$env:RAG_MODE = "local"`. Rebuilding replaces executed notebook outputs and the shared dashboard.
- Daily Yahoo Finance data via yfinance covers December 20, 2024 through December 18, 2026 where available. CRWV begins March 28, 2025. Notebook 10 reads cached CSVs and downloads missing tickers. A refresh can revise adjusted prices. Data availability is capped by design.
- Source URLs for PDFs are in both registries. The [delay notice](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000095/0001045810-26-000095-index.htm) and [quarterly filing](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000101/0001045810-26-000101-index.html) were accepted after the close. The partner sample includes two SEC filings, a joint announcement and an investor article. It is not a comprehensive news history.

## Interpret the forecast

Edit scenarios.json using decimal quarterly QQQ and NVDA returns, then rerun 12–13. Keep bear, base and bull in ascending order. A quarterly result is the sum of each assumed return times its daily regression coefficient. The same 252-session fit through the December 4 close applies to both quarters. The base label changes outside ±3%. Inputs and label thresholds are illustrative judgments. Quarters are independent and confidence is low. No simulation, probability weighting, future performance tracking or causal attribution is included.

Historical tests use four or five 63-session holdouts per ticker. The shorter 126-session training window allows multiple tests given CRWV's limited history. The forecast column uses trailing factor means, while the conditional column uses observed holdout factors and is excluded from scoring. A flat forecast had lower mean absolute error for every ticker. These tests do not validate the editable quarterly scenarios. Returns, volatility and error values are decimals. No output constitutes a trading recommendation.
