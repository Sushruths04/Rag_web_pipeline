<img src="docs/media/header.webp" width="100%" alt="GRAFT Studio. Checks whether a document search finds the right page.">

GRAFT Studio checks whether a document search finds the right page. It reads your PDFs, writes questions with known answers, and scores how well the search finds them.

[Run it](#run-it) · [Build it with blocks instead](https://github.com/Sushruths04/Rag_software_stack)

## How it works

<img src="docs/media/how-it-works.webp" width="100%" alt="Read: PDFs are split into passages and facts. Ask: Questions are written from those facts, with the source page. Search: Several search setups try to find the answer. Score: Fixed rules grade them. No AI judge.">

## One real run

| What | How much |
|---|---:|
| PDFs | 6 |
| Pages | 560 |
| Test questions written | **492** |
| Time on a normal processor | about 9 minutes |

The best search setup found **90%** of the evidence it should have found. About half of what it returned was relevant. Every question points back to the exact place on the page.

<sub>Hybrid search with reranking, top 3 results: recall 0.896, precision 0.491, F1 0.635.</sub>

<img src="docs/media/Rag_web_pipeline.png" width="100%" alt="GRAFT Studio start page with the line: Ground truth your retrieval can be measured against">

## Run it

You need Python and Node.js. Start the server:

```bash
git clone https://github.com/Sushruths04/Rag_web_pipeline.git
cd Rag_web_pipeline
pip install -e . && pip install -r production/backend/requirements.txt
cd production/backend && python serve.py
```

In a second terminal, start the page and open http://localhost:5183:

```bash
cd Rag_web_pipeline/production/frontend
npm install && npm run dev
```

**It is free to try.** The `import` mode uses the included questions. The `live` mode writes new ones with your own language model key, and stops at a spending limit you set.

<sub><a href="docs/README_previous.md">Earlier version of this page</a></sub>
