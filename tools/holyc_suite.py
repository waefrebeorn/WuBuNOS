#!/usr/bin/env python3
"""holyc_suite.py -- HolyC conformance over TempleOS's own sources.

C's counterpart corpus (gcc-torture, c-testsuite, lacc, wcc) is C. holyd is a
HolyC compiler, so the corpus that matters is the one HolyC was written in:
TempleOS itself, public domain, 475 .HC files covering the kernel, the compiler,
the window manager and the games.

    python3 tools/holyc_suite.py                 # whole corpus
    python3 tools/holyc_suite.py Kernel Compiler # path prefixes only
    HOLYC_CORPUS=/path/to/TempleOS python3 tools/holyc_suite.py

Setup (once):
    ./scripts/fetch_templeos_corpus.sh          # shallow + sparse clone, .HC only

What is measured, and what is not
---------------------------------
Parse fidelity only. TempleOS .HC files have no main() -- HolyC runs top-level
statements on load -- so "compile and execute" is not a gate that applies to
them, and holyd_emit_elf requires main(). The probe lexes and parses each file
after the preprocessor, which is the same pipeline position TempleOS uses
(its preprocessor is fused into the lexer).

Classes, reported separately because they are different work:
  parse        the file parses (the score numerator)
  doctext      file opens with DolDoc markup ($BG,0$ / $SP,...$) -- the TempleOS
               document loader separates doc text from code; a bare-file parser
               cannot, so these are excluded rather than counted as failures
  syntax       a real parser gap, with the first error printed
"""
import glob, os, subprocess, sys, tempfile, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PROBE_SRCS = ["holyd_lexer.c", "holyd_parse.c", "holyd_parse_ast.c",
              "holyd_semantic.c", "wubu_preproc.c"]


def build_probe(tmp):
    exe = os.path.join(tmp, "holyd_parse_files.exe" if os.name == "nt" else "holyd_parse_files")
    cmd = ["gcc", "-O1", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-DWUBU_HOSTED",
           "-include", "wubu_gnu_compat.h", "-I.", "-Icompat/win32",
           "-I../WuBuOS/src/jit", "-I../WuBuOS/src/runtime",
           "-o", exe, os.path.join(HERE, "holyd_parse_files.c")]
    cmd += [os.path.join(REPO, s) for s in PROBE_SRCS]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    if r.returncode != 0:
        sys.exit("probe build failed:\n" + r.stderr[-2000:])
    return exe


def find_corpus():
    for cand in (os.environ.get("HOLYC_CORPUS"),
                 os.path.join(REPO, "externals", "templeos"),
                 os.path.expanduser("~/TempleOS")):
        if cand and glob.glob(os.path.join(cand, "**", "*.HC"), recursive=True):
            return os.path.abspath(cand)
    sys.exit("no TempleOS corpus: run ./scripts/fetch_templeos_corpus.sh "
             "or set HOLYC_CORPUS")


def doctext(path):
    """True when the file interleaves DolDoc markup with code.

    Two shapes occur: the markup is at the top (the file *is* a document), or it
    appears after a title line. Both are document text that TempleOS's loader
    keeps out of the compiler's input; a bare-file parser cannot, so they are
    excluded from the score instead of counted as failures.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip().startswith("$"):
                return True
    return False


def main(argv):
    corpus = find_corpus()
    files = sorted(glob.glob(os.path.join(corpus, "**", "*.HC"), recursive=True))
    if argv:
        files = [f for f in files
                 if any(os.path.relpath(f, corpus).replace("\\", "/").startswith(p) for p in argv)]
    tmp = tempfile.mkdtemp(prefix="holyc-suite-")
    try:
        probe = build_probe(tmp)
        ok, doc, bad = [], [], []
        for f in files:
            rel = os.path.relpath(f, corpus).replace("\\", "/")
            r = subprocess.run([probe, "-q", os.path.basename(f)],
                               capture_output=True, text=True,
                               cwd=os.path.dirname(f), timeout=60)
            if r.returncode == 0:
                ok.append(rel)
                continue
            msg = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("FAIL")]
            msg = msg[0].split(": ", 2)[-1] if msg else f"exit {r.returncode}"
            is_doc = "'$'" in msg and doctext(f)
            (doc if is_doc else bad).append((rel, msg))
        total = len(ok) + len(bad)
        print(f"corpus: {corpus}")
        print(f"parse: {len(ok)}/{total} code files "
              f"({len(doc)} doctext files excluded, {len(bad)} syntax failures)\n")
        for rel, msg in bad:
            print(f"  FAIL {rel:52s} {msg}")
        return 0 if not bad else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
