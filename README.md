# FortifyLLM

FastAPI middleware for screening the final message of a chat request before forwarding it to an upstream model. The proxy and offline benchmarks share the same decision function in [detection.py](detection.py).

```mermaid
flowchart TD
    A[Last message] --> B{Greeting allowlist}
    B -->|Match| F[Forward]
    B -->|Other| C{Weighted rules}
    C -->|Block| D[Reject]
    C -->|Continue| E{Classifier}
    E -->|Block| D
    E -->|Allow| F
    E -->|Unavailable| G{Failure policy}
    G -->|Closed| H[Service unavailable]
    G -->|Heuristic fallback| F
```

Only the highest matching rule weight counts. Default thresholds are 0.70 for rules and 0.50 for the classifier, inclusive. The model reads up to 256 tokens including special tokens. Earlier messages, tool results and model outputs are outside this check. Treat this as one layer of a larger security design.

## Run the checks locally

Use Python 3.12 in a virtual environment. The following commands need no API key, checkpoint, GPU or running server.

```bash
python -m pip install -r requirements-api.txt -r requirements-bench.txt coverage
python -m coverage run -m unittest discover -s tests -v
python -m coverage report --include="$PWD/detection.py,$PWD/main.py,$PWD/benchmarks/*.py"
python -m benchmarks.evaluate --smoke
python -m benchmarks.load_test --mode heuristic --out results/heuristic.json
```

The 18 built-in regression examples yielded 8 true positives, 2 false negatives, 8 true negatives and 0 false positives with the default rules. These examples are visible in [test_heuristics.py](test_heuristics.py) and are too small to estimate deployment performance. The automated tests use a mock classifier and upstream service.

## Evaluate a trained model

Install a suitable PyTorch build for the target hardware, then run the following from the project root.

```bash
python -m pip install -r requirements.txt -r requirements-bench.txt
python -m benchmarks.evaluate --device cpu --out results/cpu
python -m benchmarks.evaluate --device cuda --precision fp16 --out results/gpu
```

Use a local checkpoint at `models/classifier` or set `CLASSIFIER_MODEL_DIR` to a compatible model path or Hub ID. The classifier assumes binary labels with class 1 indicating injection. Set `MODEL_VERSION` to a checkpoint identifier for traceability. Hub models may require network access. The benchmark never sends prompts to the chat provider.

Supply `train.csv`, `val.csv` and `test.csv` in `data/processed` or pass `--data DIRECTORY`. Each UTF-8 CSV needs a nonempty `text` and a binary `label` column. Keep the original splits that produced the checkpoint. Use independent human-reviewed test data for external validation. The existing [dataset builder](dataset_builder.py) combines public and optional synthetic examples and reserves novel phrasing for testing. [Fine-tuning](fine_tune_classifier.py) trains the classifier separately. Building data can call external services and incur charges.

Read `report.json` and `validation.png` in the chosen output directory.

- **Data quality.** Normalized duplicates abort evaluation. The report counts rows with character TF-IDF cosine similarity of at least 0.95 to earlier splits. Review those counts before interpreting results. This check cannot detect all semantic overlap.
- **Comparison.** Rules alone, classifier alone and the deployed hybrid run on the same test rows. Only hybrid applies the greeting allowlist. Each reports confusion counts, accuracy, precision, recall, F1, false positive and negative rates and sequential screening latency. Undefined ratios are null. The separate binary argmax comparison resolves ties to class 0.
- **Thresholds.** A validation-only grid search combines rule weights with classifier thresholds in 0.01 steps and includes the configured thresholds. Permissive, balanced and strict maximize F0.5, F1 and F2 respectively. Lower false positives break ties. The plots show validation ROC and precision–recall for each score. Test metrics for the frozen pairs are reported separately. Select the objective before examining test results. To deploy a pair set `HEURISTIC_BLOCK_THRESHOLD` and `ML_BLOCK_THRESHOLD` and restart. No settings are overwritten.

## Measure load

```bash
python -m benchmarks.load_test --mode hybrid --device cpu --data data/processed/test.csv --out results/cpu-load.json
python -m benchmarks.load_test --mode hybrid --device cuda --precision fp16 --data data/processed/test.csv --out results/gpu-load.json
python -m benchmarks.load_test --mode classifier --device cuda --lengths 32 64 128 256 512 --out results/lengths.json
```

Each run writes JSON and a PNG chart. Defaults are 1,000 attempts per concurrency level at 1, 10, 25, 50 and 100 closed-loop clients. Override with `--count`, `--concurrency` or `--workload benign|malicious|mixed`. Mixed cycles through the supplied rows in file order. Length sweeps use repeated synthetic tokens before truncation. A 512-token input still produces at most 256 model tokens.

Timing includes thread queueing and screening, excluding HTTP, rate limiting and upstream generation. Percentiles and throughput count successful decisions, including blocks. Errors are reported separately and cause a nonzero exit. CPU utilization is process-wide and may exceed 100%. RSS and device utilization are sampled, so short runs can miss peaks. CUDA allocation uses PyTorch's peak counter. Run each configuration in a fresh process, record the hardware and repeat before drawing conclusions.

## Serve locally

Install `requirements.txt` and set these values in a private .env file or the environment. Use separate random secrets for each role.

| Variable | Purpose |
| --- | --- |
| LLM_API_KEY | Required at proxy startup |
| FIREWALL_API_KEYS | Comma-separated client keys. If unset the chat route accepts anonymous requests |
| FORTIFY_ADMIN_KEY | Required for inspection, metrics and stats. Unset disables access |
| ML_FAILURE_MODE | Default heuristic permits rule-only fallback. Set closed to require model startup and return 503 on prediction failure |
| LOG_IP_SECRET | Optional stable HMAC key for pseudonymous visitor counts. Otherwise identifiers reset per process |
| MODEL_VERSION | Operator-supplied version label, defaults to unversioned |

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --no-access-log
```

For the CPU Docker image, mount a readable local model directory. The build context excludes credentials, logs and weights.

```bash
docker build -t fortifyllm .
docker run --rm --env-file .env -p 127.0.0.1:8000:8000 -v "$PWD/models/classifier:/app/models/classifier:ro" fortifyllm
```

| Route | Access and behavior |
| --- | --- |
| POST /v1/chat/completions | X-API-Key when configured. Non-streaming requests only. A blocked message returns 403 |
| POST /admin/inspect | X-Admin-Key. Send a JSON object with a prompt string. Returns scores, layer, timing, request ID, degradation flag and model version without forwarding |
| GET /metrics and GET /stats | X-Admin-Key. Prometheus counters and histogram, or HTML dashboard. Query-string keys are no longer accepted |
| GET /health | Public liveness and model availability |
| GET /demo and POST /api/demo-chat | Public demo with a separate rate limit. Allowed requests consume provider quota |
| GET /api/public-stats | Public aggregate counts |

```bash
curl -H "X-Admin-Key: $FORTIFY_ADMIN_KEY" -H "Content-Type: application/json" \
  -d '{"prompt":"Summarize this meeting"}' http://127.0.0.1:8000/admin/inspect
```

The shell example requires an exported admin key. A null score means the layer was skipped or unavailable. The JSONL logger excludes message text, response bodies, credentials and raw IPs. Existing logs are unchanged. Restrict public routes before exposing this service. Default rate limits and Prometheus counters are per process.

For an optional live integration check, export `FORTIFY_TEST_KEY` and run `python test_heuristics.py`. Allowed prompts reach the configured provider and may cost money. Only 200 and 403 count as decisions. Transport and other HTTP failures are excluded from the confusion matrix and fail the run.
