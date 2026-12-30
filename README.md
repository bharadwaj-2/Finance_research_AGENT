# Financial Research API

Ask questions about annual reports and check the sentiment of financial headlines. The project combines Retrieval-Augmented Generation (RAG) with a fine-tuned FinBERT model, served through FastAPI and deployed to Azure by GitHub Actions.

## Features

- Upload PDF or TXT reports from the web page
- Ask questions and see which pages were searched
- Classify text as positive, negative or neutral
- Generate an investment memo (Streamlit app or CLI)
- Automated testing, image build and deployment

## Architecture

```mermaid
flowchart LR
    U[Web page] --> API[FastAPI]
    API -->|upload| C[Chunk] --> E[MiniLM embeddings] --> DB[(ChromaDB)]
    API -->|ask| R[Retrieve 6 chunks] --> L[LLM on Groq]
    DB --> R
    API -->|sentiment| F[Fine-tuned FinBERT]
    GH[GitHub Actions] --> ACR[Azure Container Registry] --> ACA[Azure Container Apps] --> API
```

1. A report is split into chunks of about 1,500 characters with 200 overlapping.
2. Each chunk is embedded with `all-MiniLM-L6-v2` and stored in ChromaDB.
3. For a question, the 6 most similar chunks are retrieved.
4. The model on Groq (`openai/gpt-oss-120b` by default) is asked to answer from those chunks.

## Sentiment model

[ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) fine-tuned on [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) for 3 epochs (learning rate 2e-5, batch size 32). 10% of the training split was used to pick the best epoch, and the dataset's validation split was kept for testing.

| Model | Macro F1 |
|---|---|
| FinBERT, before fine-tuning | 0.668 |
| Fine-tuned | **0.840** |

The fine-tuned model is at [brdwj-2/finbert-ft](https://huggingface.co/brdwj-2/finbert-ft). Training code: [notebooks/finetune_finbert.ipynb](notebooks/finetune_finbert.ipynb).

## Run locally

You need Python 3.11, Git and a [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/bharadwaj-2/Finance_research_AGENT.git
cd Finance_research_AGENT
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-api.txt pytest huggingface_hub
```

Download the model:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('brdwj-2/finbert-ft', local_dir='finbert-ft')"
```

Create a `.env` file (no spaces around `=`):

```
GROQ_API_KEY=your_key
SENTIMENT_MODEL=./finbert-ft
```

Start the server:

```bash
uvicorn api.main:app --reload --env-file .env
```

Open `http://localhost:8000` for the web page, or `/docs` for the API documentation.

## API

| Method | Path | Input | Returns |
|---|---|---|---|
| GET | `/` | | Web page |
| GET | `/health` | | Status |
| POST | `/ask` | `{"text": "..."}` | Answer and sources |
| POST | `/sentiment` | `{"text": "..."}` | Label and score |
| POST | `/upload` | Form: `file`, `company`, `year` | File name and page count |

## Other ways to use it

```bash
streamlit run app.py                 # Streamlit app
python ingest.py data/report.pdf --company Infosys --year 2025
python main.py --file data/report.pdf --company Infosys --year 2025 --report
```

The last two read `GROQ_API_KEY` from your environment (`ingest.py` does not need it).

## Tests

```bash
python -m pytest
```

The tests use stand-ins for the models, so they need no API key.

## Run with Docker

Download the model first, so it is copied into the image.

```bash
docker build -t fin-api .
docker run -p 8000:8000 --env-file .env fin-api
```

## Deploy to Azure

The first deployment is manual. Replace the resource names with your own.

```bash
az login
az group create --name fin-rg --location centralindia
az acr create --resource-group fin-rg --name <registry> --sku Basic --admin-enabled true
az acr login --name <registry>
docker tag fin-api <registry>.azurecr.io/fin-api:v1
docker push <registry>.azurecr.io/fin-api:v1
az containerapp env create --name fin-env --resource-group fin-rg --location centralindia --environment-mode WorkloadProfiles
```

Create the app in one line. Get the registry password with `az acr credential show --name <registry>`.

```bash
az containerapp create --name fin-api --resource-group fin-rg --environment fin-env --image <registry>.azurecr.io/fin-api:v1 --registry-server <registry>.azurecr.io --registry-username <registry> --registry-password <password> --target-port 8000 --ingress external --cpu 2 --memory 4Gi --min-replicas 0 --max-replicas 1 --secrets groq-key=<your_key> --env-vars GROQ_API_KEY=secretref:groq-key SENTIMENT_MODEL=./finbert-ft
```

Restrict access to your own IP address, because the API has no login:

```bash
az containerapp ingress access-restriction set --name fin-api --resource-group fin-rg --rule-name my-ip --ip-address <your_ip>/32 --action Allow
```

## CI/CD

| Workflow | Runs on | Steps |
|---|---|---|
| `ci.yml` | Every push and pull request | Tests |
| `deploy.yml` | Push to `main`, or manually | Test, download model, build, check sentiment on the container, push, deploy |

GitHub signs in to Azure with OpenID Connect, so no Azure password is stored. To set it up:

1. Create a user-assigned managed identity and give it the Contributor role on the resource group.
2. Add a federated credential for your repository's `main` branch. Use the exact subject shown in the login error if it does not match.
3. Add the repository secrets `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` and `AZURE_SUBSCRIPTION_ID`.
4. Change the registry, app and model names in `deploy.yml`.

## Project structure

```
api/          FastAPI service and web page
src/          RAG pipeline, question answering, memo generation
tests/        API tests
notebooks/    Demo and training notebooks
app.py        Streamlit app
main.py       Command line tool
ingest.py     Add a report to the index
Dockerfile
.github/workflows/
```

## Limitations

- The API has no authentication or rate limiting.
- Uploads and the index are lost when the cloud container restarts or is redeployed.
- Search covers all uploaded reports, so answers can mix companies.
- Scanned (image-only) PDFs are not supported.
- Answer accuracy and latency have not been formally measured. Check important figures against the report.

## Next steps

- [ ] Evaluate answers on 30–50 questions from real annual reports
- [ ] Measure p95 latency
- [ ] Filter search by company
- [ ] Add authentication and persistent storage

## Disclaimer

For learning and research only. This is not investment advice.

## Screenshots

![Screenshot 1](screenshot1.png)

![Screenshot 2](screenshot2.png)

![Screenshot 3](screenshot3.png)
