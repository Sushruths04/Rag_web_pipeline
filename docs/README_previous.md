<p align="center"><img src="../docs/banner.svg" alt="GRAFT" width="100%"></p>

<p align="center"><img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"> <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"> <img src="https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=white" alt="React"></p>

<p align="center">
<img src="../docs/media/Rag_web_pipeline.png" width="80%" alt="Start page, run locally" title="Start page, run locally">
<br><sub>Start page, run locally</sub></p>

## At a glance

```mermaid
flowchart TB
n0["PDFs"] --> n1["Chunks and facts"]
n1["Chunks and facts"] --> n2["Question-answer pairs"]
n2["Question-answer pairs"] --> n3["Retrieval index"]
n3["Retrieval index"] --> n4["LLM-free scoring"]
n4["LLM-free scoring"] --> n5["HTML report"]
classDef s fill:#eef2ff,stroke:#6366f1,stroke-width:2px,color:#111827
class n0,n1,n2,n3,n4,n5 s
```

**Drop in a folder of PDFs and get question-answer ground truth, a retrieval index and a scored report, live in the browser.**

## Reference run

6 PDFs, 560 pages → 3,008 chunks → 492 question-answer pairs, all 19 stages in about 9 minutes on CPU. Best setup (hybrid + rerank, top 3): recall 0.896, precision 0.491, F1 0.635.

## How it works

`PDFs → chunks → facts → question-answer pairs with page and box source → retrieval index → LLM-free scoring → HTML report`

## Run it

```bash
pip install -e . && pip install -r production/backend/requirements.txt
(cd production/backend && python serve.py)
(cd production/frontend && npm install && npm run dev)   # http://localhost:5183
```

## Two modes

`import` (free) uses the bundled question-answer pairs. `live` (paid) generates new ones with your LLM endpoint from `.env`, with a spending cap.

## Related

- [Rag_software_stack](https://github.com/Sushruths04/Rag_software_stack): the drag-and-drop block builder on the same engine

---

The earlier, longer notes are kept in [docs/README_original.md](../docs/README_original.md).
