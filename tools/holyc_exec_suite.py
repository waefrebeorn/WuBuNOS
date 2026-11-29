#!/usr/bin/env python3
"""holyc_exec_suite.py -- HolyC semantics: compile each fixture and RUN it.

The parse corpus (tools/holyc_suite.py) proves holyd accepts TempleOS's own
sources. It cannot prove holyd computes the right thing -- which is how
`4<3<2` sat at 1 for months while every file parsed.

This suite is the executable half: each case is a HolyC expression or block fed
to tools/holyd_run.c, which compiles it in-process (hd_eval) and returns the
value. Expected values come from HolyC.DD / the HolyC language reference, not
from whatever holyd printed -- if they disagree, the fixture is a bug report.

    python3 tools/holyc_exec_suite.py
    python3 tools/holyc_exec_suite.py --verbose

Setup: gcc on PATH (MinGW acceptable). Builds holyd_run into a temp dir.
"""
import os, subprocess, sys, tempfile, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SRCS = ["tools/holyd_run.c", "tools/std_jit_stub.c", "holyd_lexer.c",
        "holyd_parse.c", "holyd_parse_ast.c", "holyd_semantic.c",
        "holyd_codegen.c", "holyd_codegen_emit.c", "holyd_codegen_expr.c",
        "holyd_codegen_stmt.c", "holyd_codegen_api.c", "holyd_runtime.c",
        "wubu_preproc.c"]

# (name, holyc source, expected value, why it is in the suite)
CASES = [
    # --- operator semantics, straight from HolyC.DD's precedence table -----
    ("arith",            "2*3+4", 10, "mul before add"),
    ("precedence",       "1+2*3", 7, ""),
    ("parens",           "(1+2)*3", 9, ""),
    # HolyC.DD's table puts & ^ | ABOVE + - (deliberate reordering vs C), so
    # 1&2+3 is 1&(2+3) = 1. holyd already does this; C would say 3.
    ("bitwise-above-add", "1&2+3", 1, "HolyC: & binds tighter than + (1 & 5)"),
    # * / % bind tighter than ^ in HolyC, so 6^2*3 is 6^(2*3) = 6^6 = 0;
    # C's (6^2)*3 would be 12.
    ("mul-above-xor", "6^2*3", 0, "HolyC: * above ^"),
    ("shl",              "1<<10", 1024, ""),
    ("shr",              "1024>>3", 128, ""),
    ("xor",              "0xFF^0x0F", 0xF0, ""),
    ("hex literal",      "0xFF", 255, ""),

    # --- chained comparisons: HolyC's, not C's ----------------------------
    ("chain true",       "2<3<4", 1, "HolyC: 2<3 && 3<4"),
    ("chain false",      "4<3<2", 0, "C would say (4<3)<2 = 1 -- the bug this found"),
    ("chain four",       "1<2<3<4", 1, ""),
    ("chain break",      "1<2<3<0", 0, ""),
    ("chain mixed",      "13<=14<20", 1, "the HolyC.DD example"),
    ("chain mixed off",  "13<=25<20", 0, ""),
    ("single lt",        "5<5", 0, "one comparison still left-assoc-safe"),
    ("single le",        "5<=5", 1, ""),

    # --- integer signedness / truncation ---------------------------------
    ("div trunc",        "7/2", 3, "truncation toward zero"),
    ("div neg",          "0-7/2", -3, ""),
    ("mod pos",          "7%3", 1, ""),
    ("mod neg",          "(0-7)%3", -1, "C/HolyC: sign follows the dividend"),
    ("unary minus",      "0-5", -5, ""),

    # --- statements and control flow through hd_eval's block path --------
    ("if true",          "{I64 r=0; if(1) r=5; r;}", 5, ""),
    ("if false",         "{I64 r=0; if(0) r=5; r;}", 0, ""),
    ("ternary",          "1?2?3:4:5", 3, "nested conditional"),
    ("while",            "{I64 i=0,s=0; while(i<5){ s=s+i; i=i+1; } s;}", 10, ""),
    ("for",              "{I64 s=0; for(I64 i=0;i<5;i=i+1) s=s+i; s;}", 10, ""),
    ("local var",        "{I64 a=2,b=3; a*b+4;}", 10, ""),

    # --- range switch: `case LO...HI:` ----------------------------------
    ("switch plain",     "{I64 x=2,r=9; switch(x){case 2: r=5; break; default: r=7;} r;}", 5, ""),
    ("switch range hit", "{I64 x=3,r=9; switch(x){case 0...7: r=1; break; default: r=7;} r;}", 1, ""),
    ("switch range hi",  "{I64 x=7,r=9; switch(x){case 0...7: r=1; break; default: r=7;} r;}", 1, "inclusive high bound"),
    ("switch range lo",  "{I64 x=0,r=9; switch(x){case 0...7: r=1; break; default: r=7;} r;}", 1, "inclusive low bound"),
    ("switch range above","{I64 x=8,r=9; switch(x){case 0...7: r=1; break; default: r=7;} r;}", 7, ""),
    ("switch range below","{I64 x=0-1,r=9; switch(x){case 0...7: r=1; break; default: r=7;} r;}", 7, "negative side"),
]


def build(tmp):
    exe = os.path.join(tmp, "holyd_run.exe" if os.name == "nt" else "holyd_run")
    cmd = ["gcc", "-O1", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-DWUBU_HOSTED",
           "-include", "wubu_gnu_compat.h", "-I.", "-Icompat/win32",
           "-I../WuBuOS/src/jit", "-I../WuBuOS/src/runtime", "-o", exe]
    cmd += [os.path.join(REPO, s) for s in SRCS]
    if os.name == "nt":
        cmd.append("-lpsapi")   # holyd_run names the faulting module on Windows
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    if r.returncode != 0:
        sys.exit("build failed:\n" + "\n".join(l for l in r.stderr.splitlines() if "error" in l)[:3000])
    return exe


def main(argv):
    verbose = "--verbose" in argv
    tmp = tempfile.mkdtemp(prefix="holyc-exec-")
    try:
        exe = build(tmp)
        passed = failed = 0
        for name, src, want, note in CASES:
            r = subprocess.run([exe, "-e", src], capture_output=True, text=True,
                               cwd=tmp, timeout=60)
            got = (r.stdout + r.stderr).strip().splitlines()
            got = got[0] if got else "<crashed rc=%d>" % r.returncode
            ok = got == str(want)
            passed += ok
            failed += not ok
            if not ok or verbose:
                print(f"  {'ok  ' if ok else 'FAIL'} {name:20s} {src[:52]:54s} got={got} want={want}")
                if not ok and note:
                    print(f"       note: {note}")
        print(f"=== holyc_exec: {passed} passed, {failed} failed (of {len(CASES)}) ===")
        return 0 if failed == 0 else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
