# labcoat provenance helpers for R, vendored into <study>/labcoat/prov.R by `lc init`. Base R only.
#
# Every check (allowlist, lock, selectors, formatting, hashes) runs in labcoat/prov.py, so R and Python results are
# identical and `lc check numbers` can recompute every number. Set LABCOAT_PYTHON if `python3` is not on the PATH.
#
#   source("labcoat/prov.R")
#   t1 <- prov_load("table1")                      # refuses names not in sources.json, files changed since sources.lock
#   n <- prov_numbers()
#   n$emit("BestF", source = "table1", selector = "col=f1; where model==CNN-BiLSTM && level==pixel", fmt = "{:.3f}")
#   n$emit("GapPts", value = gap * 100, fmt = "{:.1f}", sources = "table1", how = "best minus LR, x100")   # derived
#   n$write()                                      # numbers file + labcoat/numbers.json; returns the formatted values
#   ggsave("paper/figures/fig2.pdf"); prov_record_output("paper/figures/fig2.pdf", inputs = "table1")
#
# Formats are Python format strings ("{:.3f}", "{:.1%}"). In R Markdown or Quarto, write {{BestF}} in the prose and
# call prov_render("paper/article.Rmd", "paper/article.rendered.Rmd") before knitting.

.prov_root <- function() {
  root <- Sys.getenv("LABCOAT_ROOT")
  if (nzchar(root)) return(normalizePath(root))
  d <- normalizePath(getwd())
  repeat {
    if (file.exists(file.path(d, "labcoat", "state.json"))) return(d)
    up <- dirname(d)
    if (up == d) stop("no labcoat/state.json above the working directory; run lc init", call. = FALSE)
    d <- up
  }
}

.prov_python <- function() {
  py <- Sys.getenv("LABCOAT_PYTHON")
  if (nzchar(py)) return(py)
  for (cand in c("python3", "python")) if (nzchar(Sys.which(cand))) return(cand)
  stop("no python on the PATH; set LABCOAT_PYTHON", call. = FALSE)
}

.prov_call <- function(...) {
  root <- .prov_root()
  old <- Sys.getenv("LABCOAT_ROOT", unset = NA)
  Sys.setenv(LABCOAT_ROOT = root)
  on.exit(if (is.na(old)) Sys.unsetenv("LABCOAT_ROOT") else Sys.setenv(LABCOAT_ROOT = old))
  args <- c(shQuote(file.path(root, "labcoat", "prov.py")), vapply(c(...), shQuote, ""))
  out <- suppressWarnings(system2(.prov_python(), args, stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  if (!is.null(status) && status != 0) stop(paste(out, collapse = "\n"), call. = FALSE)
  out
}

.prov_script <- function(script = NULL) {
  if (!is.null(script)) return(normalizePath(script, mustWork = FALSE))
  f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  if (length(f)) return(normalizePath(f[1], mustWork = FALSE))
  if (requireNamespace("knitr", quietly = TRUE) && !is.null(knitr::current_input()))
    return(normalizePath(knitr::current_input(), mustWork = FALSE))
  stop("cannot tell which script is running; pass script = \"path/to/script.R\"", call. = FALSE)
}

.json_str <- function(x) {
  x <- gsub("\\\\", "\\\\\\\\", x)
  x <- gsub("\"", "\\\\\"", x)
  x <- gsub("\n", "\\\\n", x)
  x <- gsub("\t", "\\\\t", x)
  paste0("\"", x, "\"")
}

.json <- function(x) {
  if (is.null(x)) return("null")
  if (is.list(x)) {
    if (!is.null(names(x)))
      return(paste0("{", paste(.json_str(names(x)), vapply(x, .json, ""), sep = ":", collapse = ","), "}"))
    return(paste0("[", paste(vapply(x, .json, ""), collapse = ","), "]"))
  }
  if (is.numeric(x)) {
    if (length(x) != 1 || !is.finite(x)) stop("numbers must be single finite values", call. = FALSE)
    return(formatC(x, digits = 17, format = "g"))
  }
  .json_str(as.character(x))
}

# Absolute path of an allowlisted, locked source.
prov_path <- function(name) .prov_call("path", name)[[1]]

# An allowlisted, locked CSV as a data frame. Extra arguments go to read.csv.
prov_load <- function(name, ...) utils::read.csv(prov_path(name), ...)

# Collect numbers, then write them all at once with $write().
prov_numbers <- function(script = NULL) {
  script <- .prov_script(script)
  items <- list()
  emit <- function(key, source = NULL, selector = NULL, fmt = "{:.3f}", scale = 1, value = NULL, sources = NULL,
                   how = NULL) {
    if (!grepl("^[A-Za-z]+$", key)) stop(sprintf("key %s must be letters only", key), call. = FALSE)
    if (key %in% vapply(items, `[[`, "", "key")) stop(sprintf("duplicate key %s", key), call. = FALSE)
    it <- list(key = key, fmt = fmt, scale = scale)
    if (!is.null(source)) {
      it$source <- source
      it$selector <- selector
    } else if (!is.null(value)) {
      if (is.null(sources) || is.null(how))
        stop(sprintf("%s: a derived number needs sources = c(...) and how = \"...\"", key), call. = FALSE)
      it$value <- value
      it$sources <- as.list(sources)
      it$how <- how
    } else {
      stop(sprintf("%s: give source + selector, or value + sources + how", key), call. = FALSE)
    }
    items[[length(items) + 1]] <<- it
    invisible(key)
  }
  write <- function(out = NULL) {
    spec <- tempfile(fileext = ".json")
    on.exit(unlink(spec))
    body <- list(script = script, items = items)
    if (!is.null(out)) body$out <- out
    writeLines(.json(body), spec, useBytes = TRUE)
    lines <- .prov_call("emit", spec)
    kv <- strsplit(lines[grepl("\t", lines)], "\t", fixed = TRUE)
    invisible(stats::setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1)))
  }
  list(emit = emit, write = write)
}

# Register a generated figure or table in labcoat/manifest.json.
prov_record_output <- function(path, inputs = character(), script = NULL) {
  invisible(.prov_call("record", normalizePath(path), .prov_script(script), inputs))
}

# Fill {{Key}} placeholders in a Markdown, R Markdown or Quarto file from labcoat/numbers.json.
prov_render <- function(src, dst) invisible(.prov_call("render", normalizePath(src), normalizePath(dst, mustWork = FALSE)))
