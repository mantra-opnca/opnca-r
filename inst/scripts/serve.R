# Start opnca_serve() from the command line (opnca-r#25), so a program that
# supervises the app passes settings as arguments instead of writing R code:
#
#   Rscript serve.R --data-path input/analysis.csv --port 0 --lock-dataset
#
# Run with --help for every option. Exits with status 0 after an orderly stop
# and status 2 on a usage error.
`%||%` <- function(x, y) if (is.null(x)) y else x

usage <- function() {
  cat(
    "Usage: Rscript serve.R --data-path FILE [options]\n\n",
    "Serve the opnca app for one dataset (see ?opnca::opnca_serve).\n\n",
    "  --data-path FILE        CSV or RDS file to analyse (required)\n",
    "  --label TEXT            name shown for the dataset\n",
    "  --context KEY=VALUE     label recorded with the run (repeatable)\n",
    "  --mapping FILE          JSON object of role = column\n",
    "  --host HOST             127.0.0.1 (default) or localhost\n",
    "  --port N                port, or 0 (default) for a free one\n",
    "  --base-path PATH        path a reverse proxy serves the app under\n",
    "  --allowed-host HOST     extra Host header value to accept (repeatable)\n",
    "  --output-dir DIR        directory a finished run may be saved into\n",
    "  --no-overwrite          a run saved to --output-dir is never replaced\n",
    "  --require-blq-rules     the three BLQ rules must be chosen (or preset);\n",
    "                          none is picked for the user\n",
    "  --require-explicit-settings\n",
    "                          the BLQ rules, the BLQ method and the unit labels must\n",
    "                          be chosen (or preset); nothing is defaulted for the user\n",
    "  --require-explicit-units\n",
    "                          the unit labels must be declared (the --mapping `units`\n",
    "                          key) or typed; the default labels are never assumed\n",
    "  --no-guess-roles        do not guess column roles from column names; a role\n",
    "                          the --mapping does not give starts empty\n",
    "  --lock-dataset          refuse uploads and demo datasets\n",
    "  --no-persist-mapping    do not remember the column mapping in the browser\n",
    "  --storage-namespace NS  keep the remembered mapping apart (e.g. a run id)\n",
    "  --max-upload-bytes N    largest accepted request body (default 5 MiB)\n",
    "  --shutdown-token-env V  name of an environment variable holding the\n",
    "                          token for POST api/v1/shutdown\n",
    "  --api-token-env V       name of an environment variable holding a token\n",
    "                          every api/v1 route but health then requires in the\n",
    "                          X-Opnca-Api-Token header\n",
    "  --help                  show this text\n",
    sep = ""
  )
}

fail <- function(...) {
  cat("serve.R: ", ..., "\n", sep = "", file = stderr())
  usage()
  quit(status = 2L, save = "no")
}

flags <- c(
  "lock-dataset", "no-persist-mapping", "no-overwrite", "require-blq-rules", "require-explicit-settings",
  "require-explicit-units", "no-guess-roles", "help"
)
repeatable <- c("context", "allowed-host")
known <- c(
  "data-path", "label", "context", "mapping", "host", "port", "base-path", "allowed-host",
  "output-dir", "max-upload-bytes", "shutdown-token-env", "api-token-env", "storage-namespace", flags
)

parse_args <- function(argv) {
  out <- list()
  i <- 1L
  while (i <= length(argv)) {
    arg <- argv[[i]]
    if (!startsWith(arg, "--")) fail("unexpected argument '", arg, "'")
    key <- sub("^--", "", arg)
    value <- NULL
    if (grepl("=", key, fixed = TRUE)) {
      value <- sub("^[^=]*=", "", key)
      key <- sub("=.*$", "", key)
    }
    if (!(key %in% known)) fail("unknown option --", key)
    if (key %in% flags) {
      if (!is.null(value)) fail("--", key, " takes no value")
      out[[key]] <- TRUE
    } else {
      if (is.null(value)) {
        i <- i + 1L
        if (i > length(argv)) fail("--", key, " needs a value")
        value <- argv[[i]]
      }
      out[[key]] <- if (key %in% repeatable) c(out[[key]], value) else value
    }
    i <- i + 1L
  }
  out
}

args <- parse_args(commandArgs(trailingOnly = TRUE))
if (isTRUE(args$help)) {
  usage()
  quit(status = 0L, save = "no")
}
if (is.null(args[["data-path"]])) fail("--data-path is required")

context <- NULL
if (length(args$context)) {
  pairs <- args$context
  if (!all(grepl("^[^=]+=", pairs))) fail("--context takes KEY=VALUE")
  context <- stats::setNames(as.list(sub("^[^=]+=", "", pairs)), sub("=.*$", "", pairs))
}

as_number <- function(x, name) {
  if (is.null(x)) return(NULL)
  n <- suppressWarnings(as.numeric(x))
  if (is.na(n)) fail("--", name, " must be a number")
  n
}

token <- NULL
if (!is.null(args[["shutdown-token-env"]])) {
  token <- Sys.getenv(args[["shutdown-token-env"]], "")
  if (!nzchar(token)) fail("environment variable ", args[["shutdown-token-env"]], " is empty")
}

api_token <- NULL
if (!is.null(args[["api-token-env"]])) {
  api_token <- Sys.getenv(args[["api-token-env"]], "")
  if (!nzchar(api_token)) fail("environment variable ", args[["api-token-env"]], " is empty")
}

serve_args <- list(
  data_path = args[["data-path"]],
  label = args$label,
  context = context,
  mapping = args$mapping,
  host = args$host %||% "127.0.0.1",
  port = as.integer(as_number(args$port, "port") %||% 0),
  base_path = args[["base-path"]],
  allowed_hosts = args[["allowed-host"]],
  output_dir = args[["output-dir"]],
  allow_overwrite = !isTRUE(args[["no-overwrite"]]),
  require_blq_rules = isTRUE(args[["require-blq-rules"]]),
  require_explicit_settings = isTRUE(args[["require-explicit-settings"]]),
  require_explicit_units = isTRUE(args[["require-explicit-units"]]),
  guess_roles = !isTRUE(args[["no-guess-roles"]]),
  lock_dataset = isTRUE(args[["lock-dataset"]]),
  shutdown_token = token,
  api_token = api_token,
  persist_mapping = !isTRUE(args[["no-persist-mapping"]]),
  storage_namespace = args[["storage-namespace"]]
)
max_bytes <- as_number(args[["max-upload-bytes"]], "max-upload-bytes")
if (!is.null(max_bytes)) serve_args$max_upload_bytes <- max_bytes

status <- tryCatch(
  do.call(opnca::opnca_serve, serve_args),
  error = function(e) {
    cat("serve.R: ", conditionMessage(e), "\n", sep = "", file = stderr())
    1L
  }
)
quit(status = as.integer(status), save = "no")
