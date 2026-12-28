## Bench Marks

Equal treatment is the rule of law's central promise: two citizens with identical cases face identical consequences regardless of who judges them. The promise depends on judges applying rules rather than preferences, and on the public believing they do. Whether the appointing president predicts how a judge votes and what the public believes about judging are separate questions.

The empirical record leaves little room for the fiction that judging is pure law-application. Segal and Spaeth's attitudinal model shows that Supreme Court justices' votes track their pre-confirmation ideological scores closely enough to explain roughly two-thirds of the variance in civil-liberties cases. The pattern runs down the federal hierarchy. Studies of federal sentencing after *United States v. Booker* find that Republican-appointed district judges impose meaningfully longer sentences than Democratic-appointed peers, with larger gaps for Black defendants. Analyses of hundreds of thousands of circuit-court dispositions find that panels with more Republican appointees are less likely to rule for the weaker party in cases involving civil plaintiffs, immigrants, and workers. Two citizens with identical cases can reasonably expect different outcomes depending on who drew what judge.

Against that backdrop, how news outlets describe judges matters. A story that reports a ruling without noting the bench's partisan composition invites readers to treat the ruling as neutral legal output. A story that foregrounds who appointed whom invites the opposite reading, that courts are extensions of the political branches by other means. The transcript data alone cannot tell us how viewers interpret either framing.

This project measures one slice of that framing. When a cable news segment covers an actual federal court decision, how often does the coverage mention who appointed the judges? When it does, is the appointment attributed to a specific president, to a party ("GOP-appointed"), or only indirectly through ideological labels like "the conservative majority"? The archived analysis counts whole transcripts, some of which cover several stories. A reference can appear elsewhere in the broadcast.

## CNN transcripts, 2022–2025

| What the model flagged | Count | Share |
|---|---:|---:|
| Unresolved decision labels among filtered transcripts | 949 of 2,542 | 37.3% |
| Decisions among completed classifications | 565 of 1,593 | 35.5% |
| Any reference among transcripts flagged for a decision | 281 of 565 | 49.7% |
| Explicit or party label among transcripts flagged for a decision | 203 of 565 | 35.9% |
| Implicit labels only among transcripts flagged for a decision | 78 of 565 | 13.8% |

The decision screen asked about Supreme Court and federal circuit court rulings. It failed on 949 requests. If none of the failures would have been positive, the share flagged across all 2,542 transcripts would be 22.2%. If all would have been positive, it would be 59.6%. These endpoints describe missing labels alone. The filter also misses some ways of reporting rulings, and the model can misclassify transcripts. The results cannot establish a rate for all CNN coverage.

The [archived prompt](https://github.com/notnews/bench_marks/blob/8f062fd/scripts/prompts.py) counted “conservative majority” and even some named nominations as implicit. The current prompt separates president, party and ideological references. The distinction matters because the 49.7% figure includes indirect descriptions. Neither count establishes how often reporters explicitly named the appointer of a judge in the ruling.

The model returned 888 records including repeated extracts. It labeled 483 implicit, 356 explicit and 49 party-based. It assigned Trump to 379 records (42.7%), including 134 implicit ones. The president field can reflect an inference. A text match confirms only that the words occur in the transcript.

For example, in [CNN’s March 22, 2022 transcript](https://transcripts.cnn.com/show/es/date/2022-03-22/segment/02) (`row_99`), the model flagged an appeals court decision about a letter to the Yankees. Both references it then extracted concerned the Supreme Court in another story. Both match the transcript.

## Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│  STEP 0: FILTER DATA                          (filter_data.py)  │
│  Download transcripts from Dataverse → Filter for judge mentions│
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1: DECISION DETECTION      (analyze_judicial_coverage.py) │
│  LLM classifies each article:                                   │
│  • Does it cover an actual court decision?                      │
│  • Supreme Court or Circuit Court?                              │
│  • What case?                                                   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼ (only articles with decisions)
┌─────────────────────────────────────────────────────────────────┐
│  STEP 2: APPOINTMENT DETECTION   (analyze_judicial_coverage.py) │
│  Archived model labels by transcript:                          │
│  • Explicit: "appointed by President Trump"                     │
│  • Implicit: "conservative majority"                            │
│  • Party-based: "GOP-appointed judges"                          │
│  Check for matching text in the transcript                     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 3: GENERATE REPORT                    (generate_report.py)│
│  Merge stages → Generate HTML report with statistics            │
└─────────────────────────────────────────────────────────────────┘
```

Of 888 extracted records, 865 (97.4%) match the source after lowercasing and collapsing whitespace. Keeping only matches leaves the transcript counts of 281 and 203 unchanged.

## Repository Layout

```
bench_marks/
├── scripts/
│   ├── discover_patterns.py          # Analyze transcripts for pattern discovery
│   ├── filter_data.py                # Step 0: Filter + sample raw data
│   ├── analyze_judicial_coverage.py  # Steps 1-2: LLM analysis pipeline
│   ├── coverage_results.py          # Validation and counts for both prompts
│   ├── generate_report.py            # Step 3: Generate HTML and text reports
│   ├── config.py                     # Shared configuration
│   └── prompts.py                    # LLM prompt templates
├── data/
│   └── judicial_articles.csv         # Pre-filtered articles (gitignored)
├── results/
│   ├── cnn_stage1_results.json       # Decision detection output
│   ├── cnn_stage2_results.json       # Appointment mention output
│   ├── cnn_final_results.json        # Merged results
│   ├── cnn_analysis_report.txt       # Summary statistics
│   └── cnn_report.html               # Interactive HTML report
├── pyproject.toml
└── README.md
```

## Data Sources

| Source | Dataverse Link |
|--------|----------------|
| CNN | http://dx.doi.org/10.7910/DVN/ISDPJU |
| Fox News | https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/Q2KIES |
| MSNBC | https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/UPJDE1 |
| NBC | http://dx.doi.org/10.7910/DVN/ND1TCV |

Results reported here are CNN only.

## Usage

### Recount the archived labels offline

The two original stage files preserve the model outputs, including false placeholders on failed requests. The merged JSON uses null for failures and for stage 2 when no question was asked. The merge recounts individual records because eight stage 2 responses have inconsistent type totals.

```bash
uv sync --locked
uv run python scripts/analyze_judicial_coverage.py --merge --source cnn
uv run --with pytest python -m pytest -q
```

To rebuild the CNN reports and check quotes, supply the original ordered 2,542-row CSV. The repository excludes it. Its SHA-256 is `892065194edc1e023798ea2620bf37b303eacc281013c1acc2776d7e3304400f`.

```bash
uv run python scripts/generate_report.py --articles data/judicial_articles.csv
```

### Run a new analysis

The example below samples 500 transcripts, uses the current prompt, makes paid requests and replaces local results. Run it in a separate checkout to keep the archived files intact. Retain each local batch manifest and the ordered input file for retrieval. The request IDs use row positions because CNN segment IDs repeat.

```bash
uv sync
export ANTHROPIC_API_KEY="your-key-here"
```

### Full Pipeline

```bash
# Optional: Discover patterns in raw data
uv run python scripts/discover_patterns.py --raw-file data/cnn-8.csv.gz --sample 1000

# Step 0: Filter + sample raw data (download from Dataverse first)
uv run python scripts/filter_data.py --source cnn --raw-file data/cnn-8.csv.gz --sample 500 --seed 42

# Step 1: Submit decision detection batch
uv run python scripts/analyze_judicial_coverage.py --batch-submit --source cnn --stage 1

# Check status (batches complete within hours)
uv run python scripts/analyze_judicial_coverage.py --batch-status BATCH_ID

# Retrieve step 1 results
uv run python scripts/analyze_judicial_coverage.py --batch-retrieve BATCH_ID --source cnn --stage 1 \
    --articles data/cnn_judicial_articles.csv

# Step 2: Submit appointment detection batch
uv run python scripts/analyze_judicial_coverage.py --batch-submit --source cnn --stage 2 \
    --decision-results results/cnn_stage1_results.json

# Retrieve step 2 results
uv run python scripts/analyze_judicial_coverage.py --batch-retrieve BATCH_ID --source cnn --stage 2 \
    --articles data/cnn_judicial_articles.csv

# Merge results
uv run python scripts/analyze_judicial_coverage.py --merge --source cnn

# Step 3: Generate report
uv run python scripts/generate_report.py
```

### Quick Test (Synchronous)

```bash
uv run python scripts/analyze_judicial_coverage.py --pilot 5
```

## Results

- [Interactive HTML Report](https://htmlpreview.github.io/?https://github.com/soodoku/bench_marks/blob/main/results/cnn_report.html)
- [Full Results JSON](results/cnn_final_results.json)
- [Summary Statistics](results/cnn_analysis_report.txt)
