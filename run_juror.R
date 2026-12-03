# Run the LLM mock-juror experiment against the OpenAI Responses API.
#
# Design: every model x system prompt x case x condition x iteration is one
# conversation.
#   prompts/system/<name>.csv     system prompts (role), one per file, `prompt` column
#   prompts/<case>/<cond>.csv     one condition of one case, long format:
#                                 `stage`, `prompt_text`, plus metadata such as
#                                 `condition` and `order` (only needed on the first row)
# The stages of a condition are sent in order as one continuous conversation: the
# model sees all earlier stages and its own earlier replies. Each iteration starts
# a fresh conversation. Results are appended to one CSV file per model,
# outputs/<model>.csv, one row per stage.
#
# Re-running is safe: `iterations` is the target number of conversations per cell,
# and cells that already have that many in the output file are skipped. An
# interrupted run therefore resumes where it stopped.
#
# Interactive use:
#   source("R/run_juror.R")
#   run_experiment("gpt-4.1", dry_run = TRUE)            # show the design, no API calls
#   run_experiment("gpt-4.1", iterations = 30)           # everything
#   run_experiment(c("gpt-4.1", "o3"), iterations = 30)  # several models
#   run_experiment("gpt-4.1", system = "juror", cases = "murder", conditions = "sbs_pd")
#
# Command line (--models is required):
#   Rscript R/run_juror.R --models gpt-4.1 --dry-run
#   Rscript R/run_juror.R --models gpt-4.1,o3 --iterations 30
#   Rscript R/run_juror.R --models gpt-4.1 --system juror,expert --cases burglary
#
# Packages: install.packages(c("httr2", "dplyr"))

suppressPackageStartupMessages({
  library(httr2)
  library(dplyr)
})

# Base R only has %||% from 4.4.
if (!exists("%||%", mode = "function")) `%||%` <- function(x, y) if (is.null(x)) y else x

LEADING_COLS <- c("run_id", "timestamp", "model", "temperature", "system_prompt",
                  "system_prompt_file", "system_prompt_row", "case", "condition_file")
TRAILING_COLS <- c("iteration", "stage", "user_prompt", "response")
# Output column for each numbered question, by how many questions a stage asks.
ANSWER_COLS <- c("cp_not_guilty", "cp_guilty", "probability", "confidence_probability",
                 "verdict", "confidence_verdict")
QUESTION_COLS <- list(
  "2" = c("probability", "confidence_probability"),   # case summary stage
  "6" = ANSWER_COLS                                     # evidence stages
)
# Columns that identify one cell of the design, for resuming.
CELL_COLS <- c("model", "temperature", "system_prompt_file", "system_prompt_row",
               "case", "condition_file")

# Directory this script lives in, whether run with Rscript or source()d.
script_dir <- function() {
  for (i in rev(seq_len(sys.nframe()))) {
    ofile <- sys.frame(i)$ofile
    if (!is.null(ofile)) return(dirname(ofile))
  }
  file_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(file_arg)) return(dirname(sub("^--file=", "", file_arg[1])))
  getwd()
}

# Walk up to find the project root (holds .env / .git).
find_root <- function(start = SCRIPT_DIR) {
  dir <- normalizePath(start, winslash = "/")
  repeat {
    if (file.exists(file.path(dir, ".env")) || dir.exists(file.path(dir, ".git"))) return(dir)
    parent <- dirname(dir)
    if (parent == dir) return(normalizePath(start, winslash = "/"))
    dir <- parent
  }
}

SCRIPT_DIR <- script_dir()

get_api_key <- function() {
  env_file <- file.path(find_root(), ".env")
  if (file.exists(env_file)) readRenviron(env_file)
  key <- Sys.getenv("OPENAI_API_KEY")
  if (key == "") stop("OPENAI_API_KEY not set - put it in .env at the project root")
  key
}

# read.csv for the BOM-prefixed UTF-8 files, minus the harmless missing-newline warning.
read_prompt_csv <- function(path) {
  withCallingHandlers(
    read.csv(path, fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE,
             check.names = FALSE, colClasses = "character"),
    warning = function(w) {
      if (grepl("incomplete final line", conditionMessage(w))) invokeRestart("muffleWarning")
    }
  )
}

file_stem <- function(path) sub("\\.csv$", "", basename(path), ignore.case = TRUE)

# "prompt_juror.csv" -> "juror"
system_name <- function(path) sub("^prompt_", "", file_stem(path))

# Pick files from `dir` whose stem matches one of `wanted` (all if NULL).
# `wanted` may be stems ("sbs_pd"), filenames ("sbs_pd.csv"), or for system
# prompts the short name ("juror" for prompt_juror.csv).
select_files <- function(dir, wanted = NULL, name_fn = file_stem) {
  files <- sort(list.files(dir, pattern = "\\.csv$", full.names = TRUE, ignore.case = TRUE))
  if (is.null(wanted)) return(files)
  wanted <- file_stem(wanted)
  hit <- file_stem(files) %in% wanted | name_fn(files) %in% wanted
  missing <- setdiff(wanted, c(file_stem(files), name_fn(files)))
  if (length(missing)) stop("Not found in ", dir, ": ", paste(missing, collapse = ", "),
                            call. = FALSE)
  files[hit]
}

# Case folders are every folder in prompts/ except system/.
select_cases <- function(prompts_dir, wanted = NULL) {
  cases <- setdiff(sort(basename(list.dirs(prompts_dir, recursive = FALSE))), "system")
  if (is.null(wanted)) return(cases)
  missing <- setdiff(wanted, cases)
  if (length(missing)) stop("No case folder in ", prompts_dir, ": ",
                            paste(missing, collapse = ", "), call. = FALSE)
  wanted
}

# All rows of a system prompt file (normally just one).
load_system_prompts <- function(path) {
  df <- read_prompt_csv(path)
  if (!"prompt" %in% names(df)) stop(path, " has no `prompt` column", call. = FALSE)
  df$prompt
}

# One condition file -> list(meta, stages, texts). Metadata columns are filled
# down, so `condition`/`order` only need to be on the first row.
load_condition <- function(path) {
  df <- read_prompt_csv(path)
  if (!all(c("stage", "prompt_text") %in% names(df))) {
    stop(path, " needs `stage` and `prompt_text` columns", call. = FALSE)
  }
  df <- df[!is.na(df$prompt_text) & trimws(df$prompt_text) != "", , drop = FALSE]
  stage <- as.integer(df$stage)
  if (anyNA(stage) || anyDuplicated(stage)) {
    stop(path, ": every row needs a unique numeric `stage`", call. = FALSE)
  }
  df <- df[order(stage), , drop = FALSE]
  meta_cols <- setdiff(names(df), c("stage", "prompt_text"))
  meta <- lapply(df[meta_cols], \(x) {
    x <- x[!is.na(x) & trimws(x) != ""]
    if (length(x)) x[1] else NA_character_
  })
  list(meta = meta, stages = sort(stage), texts = df$prompt_text)
}

create_response <- function(api_key, model, system_prompt, history, temperature = NULL) {
  body <- list(model = model, instructions = system_prompt, input = history)
  if (!is.null(temperature)) body$temperature <- temperature

  resp <- request("https://api.openai.com/v1/responses") |>
    req_auth_bearer_token(api_key) |>
    req_body_json(body) |>
    req_timeout(600) |>
    req_retry(max_tries = 6,
              is_transient = \(r) resp_status(r) %in% c(429, 500, 502, 503, 504)) |>
    req_error(is_error = \(r) FALSE) |>
    req_perform()

  # Some OpenAI error responses are JSON labelled text/plain.
  parsed <- resp_body_json(resp, simplifyVector = FALSE, check_type = FALSE)
  if (resp_status(resp) >= 400) {
    msg <- parsed$error$message %||% paste("HTTP", resp_status(resp))
    if (!is.null(temperature) && grepl("temperature", msg, ignore.case = TRUE)) {
      stop(errorCondition(paste0("OpenAI API error: ", msg),
                          class = "temperature_unsupported"))
    }
    stop("OpenAI API error: ", msg, call. = FALSE)
  }

  texts <- c()
  for (item in parsed$output) {
    if (identical(item$type, "message")) {
      for (part in item$content) {
        if (identical(part$type, "output_text")) texts <- c(texts, part$text)
      }
    }
  }
  list(text = paste(texts, collapse = ""), id = parsed$id)
}

# Send turns one at a time as a single continuous conversation. Every request
# carries the full history so far: when turn k is sent, the model sees user turns
# 1..k-1 and its own replies 1..k-1. Returns list of list(text, id).
run_conversation <- function(api_key, system_prompt, turns, model, temperature = NULL) {
  history <- list()
  replies <- list()
  for (turn in turns) {
    history <- append(history, list(list(role = "user", content = turn)))
    reply <- create_response(api_key, model, system_prompt, history, temperature)
    history <- append(history, list(list(role = "assistant", content = reply$text)))
    replies <- append(replies, list(reply))
  }
  replies
}

# Number of numbered questions ("1. ...") in a prompt.
count_questions <- function(prompt) {
  sum(grepl("^\\s*[0-9]+\\.\\s", strsplit(prompt, "\r?\n")[[1]]))
}

# Tidy one answer: "45" / "45%" -> "45", "Not guilty." -> "not guilty";
# anything else is kept as written.
clean_answer <- function(x) {
  x <- trimws(x)
  num <- grepl("^-?[0-9]+(\\.[0-9]+)?\\s*%?\\.?$", x)
  x[num] <- sub("^(-?[0-9]+(\\.[0-9]+)?).*$", "\\1", x[num])
  verdict <- grepl("^(not guilty|guilty)[.!]?$", x, ignore.case = TRUE)
  x[verdict] <- tolower(sub("[.!]$", "", x[verdict]))
  x
}

# Best-effort split of a reply into answers to the prompt's n questions.
# Uses "1. 45" style numbering if present, otherwise one answer per line when the
# line count matches. Unparseable answers are NA; the raw reply is always kept.
parse_answers <- function(response, n) {
  out <- rep(NA_character_, n)
  if (n == 0 || is.na(response)) return(out)
  lines <- trimws(gsub("[*_`#]", "", strsplit(response, "\r?\n")[[1]]))
  lines <- lines[lines != ""]
  m <- Filter(length, regmatches(lines, regexec("^([0-9]+)\\s*[.):]\\s*(.+)$", lines)))
  if (length(m)) {
    for (x in m) {
      k <- as.integer(x[2])
      if (k >= 1 && k <= n && is.na(out[k])) out[k] <- x[3]
    }
  } else if (length(lines) == n) {
    out <- lines
  }
  clean_answer(out)
}

# Answers as a named list of output columns. Stages with a question count not in
# QUESTION_COLS fall back to answer_1, answer_2, ...
answer_columns <- function(answers) {
  cols <- QUESTION_COLS[[as.character(length(answers))]] %||%
    paste0("answer_", seq_along(answers))
  out <- setNames(as.list(rep(NA_character_, length(ANSWER_COLS))), ANSWER_COLS)
  out[cols] <- answers
  out
}

order_columns <- function(df) {
  leading <- intersect(LEADING_COLS, names(df))
  trailing <- intersect(TRAILING_COLS, names(df))
  extra <- grep("^answer_[0-9]+$", names(df), value = TRUE)
  extra <- extra[order(as.integer(sub("answer_", "", extra)))]
  answers <- c(intersect(ANSWER_COLS, names(df)), extra)
  ids <- intersect("response_id", names(df))
  middle <- setdiff(names(df), c(leading, trailing, answers, ids))
  df[, c(leading, middle, trailing, answers, ids)]
}

read_existing <- function(path) {
  if (!file.exists(path)) return(data.frame())
  read.csv(path, fileEncoding = "UTF-8-BOM", colClasses = "character",
           check.names = FALSE, na.strings = "")
}

# Write existing + new rows to path. New columns are added; old rows get blanks.
# UTF-8 with a BOM, so Excel shows curly quotes and other characters correctly.
append_to_csv <- function(new_rows, path, existing = read_existing(path)) {
  as_text <- \(df) mutate(df, across(everything(), as.character))
  combined <- bind_rows(as_text(existing), as_text(new_rows))
  dir.create(dirname(path), showWarnings = FALSE, recursive = TRUE)
  con <- file(path, "w", encoding = "UTF-8")
  on.exit(close(con))
  cat("﻿", file = con)
  write.csv(order_columns(combined), con, row.names = FALSE, na = "")
}

cell_key <- function(df) {
  do.call(paste, c(lapply(CELL_COLS, \(col) as.character(df[[col]])), sep = "\r"))
}

# Highest iteration already saved for each cell, as a named vector.
completed_iterations <- function(existing) {
  if (!nrow(existing) || !all(c(CELL_COLS, "iteration") %in% names(existing))) {
    return(integer(0))
  }
  done <- tapply(as.integer(existing$iteration), cell_key(existing), max)
  setNames(as.integer(done), names(done))
}

# Every model x system prompt x case x condition, with how many iterations are
# already saved and how many are still to run.
build_plan <- function(prompts_dir, system, cases, conditions, models, temperature,
                       iterations, existing) {
  done <- completed_iterations(existing)
  temp_label <- if (is.null(temperature)) NA_character_ else as.character(temperature)
  cells <- list()
  for (model in models) {
    for (sys_file in select_files(file.path(prompts_dir, "system"), system, system_name)) {
      sys_prompts <- load_system_prompts(sys_file)
      for (sys_row in seq_along(sys_prompts)) {
        for (case in select_cases(prompts_dir, cases)) {
          for (cond_file in select_files(file.path(prompts_dir, case), conditions)) {
            cell <- list(
              model = model, temperature = temp_label,
              system_prompt = system_name(sys_file),
              system_prompt_file = basename(sys_file), system_prompt_row = sys_row,
              case = case, condition_file = basename(cond_file)
            )
            n_done <- done[cell_key(as.data.frame(cell))]
            n_done <- if (is.na(n_done)) 0L else unname(n_done)
            cells[[length(cells) + 1]] <- c(cell, list(
              system_text = sys_prompts[sys_row],
              conversation = load_condition(cond_file),
              done = n_done, to_run = max(0L, as.integer(iterations) - n_done)
            ))
          }
        }
      }
    }
  }
  cells
}

plan_summary <- function(cells) {
  bind_rows(lapply(cells, \(c) data.frame(
    model = c$model, system_prompt = c$system_prompt, case = c$case,
    condition = sub("\\.csv$", "", c$condition_file),
    stages = length(c$conversation$texts), done = c$done, to_run = c$to_run
  )))
}

# Run the experiment.
#   models: required; one or more OpenAI model names, e.g. "gpt-4.1" or
#     c("gpt-4.1", "o3"). Each model's results go to <output_dir>/<model>.csv.
#   system, cases, conditions: which ones to run (NULL = all). Names like
#     "juror", "murder", "sbs_pd"; vectors are fine.
#   temperature: e.g. 0.7, used for every model that supports it. Models that
#     reject temperature are run without it (recorded as blank). NULL = API default.
#   iterations: target conversations per cell; existing ones in the model's file count.
#   dry_run: print the design and what would run, without calling the API.
run_experiment <- function(models, system = NULL, cases = NULL, conditions = NULL,
                           temperature = NULL, iterations = 1,
                           output_dir = file.path(find_root(), "outputs"),
                           prompts_dir = file.path(find_root(), "prompts"),
                           dry_run = FALSE) {
  if (missing(models) || !length(models) || any(trimws(models) == "")) {
    stop('Choose the model(s) to run, e.g. run_experiment(models = "gpt-4.1") ',
         'or Rscript R/run_juror.R --models gpt-4.1', call. = FALSE)
  }
  results <- lapply(unique(models), \(model) run_model(
    model, system, cases, conditions, temperature, iterations,
    output = model_output_file(output_dir, model), prompts_dir, dry_run
  ))
  invisible(bind_rows(results))
}

# "gpt-4.1" -> <output_dir>/gpt-4.1.csv; characters not allowed in file names
# (e.g. the colons in fine-tuned model ids) become "_".
model_output_file <- function(output_dir, model) {
  file.path(output_dir, paste0(gsub("[^A-Za-z0-9._-]", "_", model), ".csv"))
}

# Run (or dry-run) every cell for one model, appending to that model's file.
run_model <- function(model, system, cases, conditions, temperature, iterations,
                      output, prompts_dir, dry_run) {
  existing <- read_existing(output)
  cells <- build_plan(prompts_dir, system, cases, conditions, model, temperature,
                      iterations, existing)
  summary <- plan_summary(cells)
  print(summary, row.names = FALSE)
  n_conv <- sum(summary$to_run)
  message(sprintf("%d conversations (%d API calls) to run, writing to %s",
                  n_conv, sum(summary$to_run * summary$stages), output))
  if (dry_run || n_conv == 0) return(invisible(summary))

  api_key <- get_api_key()
  run_id <- new_run_id()
  rows <- list()
  # A model that doesn't support temperature rejects the very first request, so
  # nothing has been saved yet: re-plan and run it without temperature. Its rows
  # record temperature as blank, and later runs resume from those rows.
  rejected_temperature <- tryCatch({
    for (cell in cells) {
      conv <- cell$conversation
      n_q <- vapply(conv$texts, count_questions, integer(1), USE.NAMES = FALSE)
      for (i in cell$done + seq_len(cell$to_run)) {
        replies <- run_conversation(api_key, cell$system_text, conv$texts, cell$model,
                                    temperature)
        timestamp <- format(Sys.time(), "%Y-%m-%dT%H:%M:%S")
        for (k in seq_along(conv$texts)) {
          row <- data.frame(
            run_id = run_id,
            timestamp = timestamp,
            cell[c("model", "temperature", "system_prompt", "system_prompt_file",
                   "system_prompt_row", "case", "condition_file")],
            as.data.frame(conv$meta, check.names = FALSE),
            iteration = i,
            stage = conv$stages[k],
            user_prompt = conv$texts[k],
            response = replies[[k]]$text,
            response_id = replies[[k]]$id,
            check.names = FALSE, stringsAsFactors = FALSE
          )
          answers <- answer_columns(parse_answers(replies[[k]]$text, n_q[k]))
          for (col in names(answers)) row[[col]] <- answers[[col]]
          rows[[length(rows) + 1]] <- row
        }
        # Save after every conversation so a crash keeps completed work.
        append_to_csv(bind_rows(rows), output, existing)
        message(sprintf("[%s] %s | %s | %s | %s | iteration %d/%d done", run_id,
                        cell$model, cell$system_prompt, cell$case, cell$condition_file,
                        i, iterations))
      }
    }
    FALSE
  }, temperature_unsupported = \(e) if (length(rows)) stop(e) else TRUE)
  if (rejected_temperature) {
    message(sprintf("%s does not support temperature; running it without.", model))
    return(run_model(model, system, cases, conditions, NULL, iterations, output,
                     prompts_dir, dry_run))
  }
  result <- bind_rows(rows)
  message(sprintf("Wrote %d rows to %s", nrow(result), output))
  invisible(result)
}

run_juror <- run_experiment

new_run_id <- function() {
  paste(sprintf("%x", as.integer(runif(8, 0, 16))), collapse = "")
}

# --flag value pairs; --dry-run takes no value. Comma-separated lists allowed.
parse_cli_args <- function(args) {
  opts <- list()
  i <- 1
  while (i <= length(args)) {
    if (args[i] == "--dry-run") {
      opts$dry_run <- TRUE
      i <- i + 1
    } else if (startsWith(args[i], "--") && i < length(args)) {
      opts[[gsub("-", "_", sub("^--", "", args[i]))]] <- args[i + 1]
      i <- i + 2
    } else {
      stop("Unexpected argument: ", args[i], "\nUsage: Rscript R/run_juror.R ",
           "--models a,b [--system a,b] [--cases a,b] [--conditions a,b] ",
           "[--temperature <num|none>] [--iterations <n>] [--output-dir <dir>] [--dry-run]",
           call. = FALSE)
    }
  }
  opts
}

if (sys.nframe() == 0L) {
  opts <- parse_cli_args(commandArgs(trailingOnly = TRUE))
  split <- \(x) if (is.null(x)) NULL else trimws(strsplit(x, ",")[[1]])
  temp <- opts$temperature %||% "none"
  run_experiment(
    models = split(opts$models),
    system = split(opts$system),
    cases = split(opts$cases),
    conditions = split(opts$conditions),
    temperature = if (tolower(temp) == "none") NULL else as.numeric(temp),
    iterations = as.integer(opts$iterations %||% "1"),
    output_dir = opts$output_dir %||% file.path(find_root(), "outputs"),
    dry_run = isTRUE(opts$dry_run)
  )
}
