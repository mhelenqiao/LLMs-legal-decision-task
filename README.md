# LLMs-legal-decision-task

Mock-juror experiment runner for OpenAI models, in R. A **system prompt** sets the model's role (juror, legal expert, adviser), and a **case** is presented under several **conditions** (evidence order and response mode), in one conversation with full history. Every stage's response is appended to a CSV file, one per model.

## Setup

1. Put your key in `.env` at the project root (gitignored):
   ```
   OPENAI_API_KEY=sk-...
   ```
2. `install.packages(c("httr2", "dplyr"))`

## Prompt files

```
prompts/
  system/            one system prompt per file (the model's role)
    prompt_juror.csv
    prompt_expert.csv
    prompt_advice.csv
  burglary/          one folder per case
    sbs_pd.csv       one file per condition
    sbs_dp.csv
    eos_pd.csv
    eos_dp.csv
  hit_and_run/ ...
  murder/ ...
```

**System prompt CSV**: a `prompt` column. The name used in the output drops the `prompt_` prefix (`prompt_juror.csv` → `juror`). The role text belongs only here, not in the case files, so each case can be run under every system prompt.

**Condition CSV** (long format, one row per stage):

| Column | Meaning |
|---|---|
| `stage` | Order in which the turns are sent (1, 2, 3, …) |
| `prompt_text` | The user message for that stage |
| `condition`, `order`, … | Metadata, copied into the output. Only needed on the first row. Any extra column you add becomes an output column. |

Condition codes: `sbs` = step-by-step (one piece of evidence per stage), `eos` = end-of-sequence (all evidence for one side at once); `pd` = prosecution then defence, `dp` = defence then prosecution.

Every case has the same structure. Stage 1 is the case summary; later stages present evidence: one piece per stage (`sbs`, 9 stages total) or one side's evidence at once (`eos`, 3 stages total). Each numbered question is recorded in its own output column:

| Output column | Stage 1 (summary) question | Evidence stage question |
|---|---|---|
| `cp_not_guilty` | – | 1. P(evidence \| not guilty) |
| `cp_guilty` | – | 2. P(evidence \| guilty) |
| `probability` | 1. probability of guilt | 3. probability of guilt |
| `confidence_probability` | 2. confidence in that judgment | 4. confidence in that judgment |
| `verdict` | – | 5. verdict |
| `confidence_verdict` | – | 6. confidence in verdict |

The column is chosen by how many questions a stage asks (2 or 6, set in `QUESTION_COLS` in the script). A stage with any other number of questions is recorded in `answer_1`, `answer_2`, … instead.

To add a case, create a new folder in `prompts/` with its condition CSVs. To add a role, drop a CSV into `prompts/system/`. Both are picked up automatically.

## Running

In R / RStudio:
```r
source("R/run_juror.R")

# The model is always your choice (first argument, required):
run_experiment("gpt-4.1", dry_run = TRUE)    # show the design and what would run; no API calls
run_experiment("gpt-4.1", iterations = 30)   # every system prompt x case x condition, 30 times each

# Several models in one run. Temperature 0.7 is used where the model supports it;
# a model that doesn't (e.g. a reasoning model) is run without it automatically:
run_experiment(c("gpt-4.1", "o3"), temperature = 0.7, iterations = 30)

# A subset (any argument can be a vector):
run_experiment("gpt-4.1", system = "juror", cases = "murder",
               conditions = c("sbs_pd", "sbs_dp"), iterations = 5)
```

From a terminal (`--models` is required):
```
Rscript R/run_juror.R --models gpt-4.1 --dry-run
Rscript R/run_juror.R --models gpt-4.1,o3 --iterations 30
Rscript R/run_juror.R --models gpt-4.1 --system juror,expert --cases burglary --iterations 5
```

Use the model name exactly as the OpenAI API expects it.

| Argument (R / CLI) | Default | Notes |
|---|---|---|
| `models` / `--models` | **required** | one or more model names; each is a separate cell |
| `system` / `--system` | all | e.g. `"juror"` |
| `cases` / `--cases` | all | case folder names |
| `conditions` / `--conditions` | all | e.g. `"sbs_pd"` |
| `temperature` / `--temperature` | none (API default) | e.g. `0.7`. Used for every model that supports it; a model that rejects temperature is run without it automatically, and its `temperature` column is blank |
| `iterations` / `--iterations` | `1` | **target** conversations per cell (see below) |
| `output_dir` / `--output-dir` | `outputs/` | each model's results go to `<output_dir>/<model>.csv`, appended to, never overwritten |
| `dry_run` / `--dry-run` | `FALSE` | |

### Iterations and resuming

`iterations` is the number of conversations you want per cell (model × temperature × system prompt × case × condition), counting what is already in that model's output file. Running `iterations = 30` twice gives 30, not 60. To collect more, raise the number. Results are saved after every conversation, so if a run stops (network error, quota), run the same command again and it continues from where it stopped. To start from scratch, move or rename the model's file, or use a different `output_dir`.

## Conversation memory

Each conversation sends the stages in order, and every request includes the full history: when the model answers stage 5, it has stages 1–4 and its own answers 1–4 in context. Each iteration is a fresh conversation, so repeats are independent. The system prompt is sent as the API `instructions` on every request.

## Output

Each model gets its own file named after the model, e.g. `outputs/gpt-4.1.csv` (characters not allowed in file names, such as the `:` in fine-tuned model IDs, become `_`). Each file has one row per stage, in long format:

| Column | Meaning |
|---|---|
| `run_id`, `timestamp` | Invocation ID; when the conversation finished |
| `model`, `temperature` | API settings |
| `system_prompt`, `system_prompt_file`, `system_prompt_row` | Which role was used |
| `case`, `condition_file` | Which case folder and condition file |
| `condition`, `order`, … | Metadata from the condition file |
| `iteration`, `stage` | Conversation number within the cell; stage number |
| `user_prompt`, `response` | What was sent, and the model's raw reply |
| `cp_not_guilty`, `cp_guilty`, `probability`, `confidence_probability`, `verdict`, `confidence_verdict` | The reply split into answers to the numbered questions (see the table above; numbers as numbers, verdicts as `guilty` / `not guilty`). Best effort: blank if the reply couldn't be split, so check against `response`. |
| `response_id` | OpenAI response ID, for auditing |

The CSV is UTF-8 and opens directly in Excel; in R, read it with `read.csv(path, fileEncoding = "UTF-8-BOM")`. Close the file in Excel before running, because Windows locks open files.

## Layout

```
prompts/        system prompts and cases (see above)
R/run_juror.R   the runner
outputs/        results (gitignored)
legacy/         original R scripts, for reference
```
