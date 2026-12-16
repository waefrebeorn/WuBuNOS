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

    # --- HolyC postfix cast: expr(Type), not C's (Type)expr --------------
    ("suffix cast",      "{I64 x=5; x(I64);}", 5, "cast of an int is a no-op"),
    ("suffix cast deref","{I64 x=5; I64 *p=&x; *(p(I64 *));}", 5, "cast pointer, then deref"),
    ("suffix cast store","{I64 a[2]; a[0]=7; I64 *d=a; *d(I64 *)=9; a[0];}", 9, "write through a cast pointer"),

    # --- HolyC-only operators/features from the language reference ---------
    # backtick ` is exponentiation (highest precedence, above >> <<)
    ("backtick power",    "2`3", 8, "` is exponentiation (2^3)"),
    ("backtick power 10", "2`10", 1024, ""),
    # ^^ is logical XOR (per HolyC docs); 0/1 operands agree with bitwise,
    # but 5^^3 distinguishes: logical -> 0 (both true), bitwise -> 6.
    ("logical xor T,T",   "1^^1", 0, "^^ logical XOR"),
    ("logical xor T,F",   "1^^0", 1, ""),
    ("logical xor F,F",   "0^^0", 0, ""),
    ("logical xor 5,3",   "5^^3", 0, "logical: both nonzero -> 0 (bitwise would be 6)"),
]

# (name, whole-program source, expected) -- compiled as a translation unit with
# functions, then the entry point is called. This is where the multi-function
# bugs lived: forward calls fell through to a function-pointer load, and the
# entry-point name was read out of the AST AFTER it had been freed.
PROGRAMS = [
    ("one fn",            "I64 f(I64 x){ return x*7; }\nI64 main(){ return f(6); }\n", 42),
    ("two fns",           "I64 twice(I64 x){ return x*2; }\nI64 main(){ return twice(21); }\n", 42),
    ("forward call",      "I64 main(){ return later(4); }\nI64 later(I64 x){ return x+38; }\n", 42),
    ("three fns",         "I64 add3(I64 a,I64 b,I64 c){ return a+b+c; }\n"
                          "I64 twice(I64 x){ return x*2; }\n"
                          "I64 main(){ return add3(1,2,7); }\n", 10),
    ("nested call",       "I64 add3(I64 a,I64 b,I64 c){ return a+b+c; }\n"
                          "I64 twice(I64 x){ return x*2; }\n"
                          "I64 main(){ return add3(1,2,twice(5)); }\n", 13),
    ("recursion",         "I64 fib(I64 n){ if(n<2) return n; return fib(n-1)+fib(n-2); }\n"
                          "I64 main(){ return fib(10); }\n", 55),
    ("range + call",      "I64 f(I64 x){ switch(x){ case 0...7: return 1; default: return 0; } }\n"
                          "I64 main(){ return f(3)*10+f(9); }\n", 10),
    ("chain in fn",       "I64 in02(I64 v){ return 0<=v<3; }\nI64 main(){ return in02(2)*10+in02(7); }\n", 10),
    # the MiniCompiler.HC idiom: *dst(I64 *)++ = i, i.e. store then advance.
    ("suffix cast idiom", "I64 main(){ I64 a[4]; a[0]=0; a[1]=0; I64 *d=a; *d(I64 *)++=4; *d=9; return a[0]*10+a[1]; }\n", 49),
    ("default arg 1", "I64 f(I64 x, I64 y=10){ return x+y; } I64 main(){ return f(5); }", 15),
    ("default arg 2", "I64 f(I64 x, I64 y=10){ return x+y; } I64 main(){ return f(5,100); }", 105),
    ("default arg 3", "I64 f(I64 x, I64 y=2, I64 z=3){ return x+y+z; } I64 main(){ return f(1); }", 6),
    ("default first param", "I64 f(I64 x=1, I64 y, I64 z){ return x+y+z; } I64 main(){ return f(0,2,3); }", 5),
    ("default expression", "I64 f(I64 x, I64 y=2*3){ return x+y; } I64 main(){ return f(1); }", 7),
    ("default is call", "I64 g(I64 v){ return v*2; } I64 f(I64 x, I64 y=g(3)){ return x+y; } I64 main(){ return f(1); }", 7),
    ("default recursive callee", "I64 fact(I64 n){ return n<=1?1:n*fact(n-1); } I64 f(I64 x, I64 n=5){ return fact(n)*x; } I64 main(){ return f(2); }", 240),
    ("default loop callee", "I64 f(I64 x, I64 y=10){ I64 s=0; for(I64 i=0;i<3;i++) s+=y; return x+s; } I64 main(){ return f(1); }", 31),
    ("default pad 3", "I64 f(I64 x, I64 y=2, I64 z=3, I64 w=4){ return x+y+z+w; } I64 main(){ return f(1); }", 10),
    ("default 0 args all defaulted", "I64 f(I64 x=1, I64 y=2){ return x+y; } I64 main(){ return f(); }", 3),
    ("default full args no pad", "I64 f(I64 x, I64 y=10){ return x+y; } I64 main(){ return f(5,100); }", 105),
    ("default empty leading hole", "I64 Test(I64 i=4, I64 j, I64 k=5){ return i+j+k; } I64 main(){ return Test(,3); }", 12),
    ("default empty middle hole", "I64 f(I64 a, I64 b=20, I64 c){ return a+b+c; } I64 main(){ return f(1,,3); }", 24),
    ("default empty both ends", "I64 f(I64 a=1, I64 b=2, I64 c=3){ return a+b+c; } I64 main(){ return f(,5,); }", 9),
    ("default trailing comma", "I64 f(I64 a, I64 b, I64 c=30){ return a+b+c; } I64 main(){ return f(1,2,); }", 33),
    ("default hole expr default", "I64 f(I64 a, I64 b=2*3, I64 c){ return a+b+c; } I64 main(){ return f(1,,4); }", 11),
    ("default multi holes", "I64 f(I64 a=1, I64 b=2, I64 c=3, I64 d=4){ return a+b+c+d; } I64 main(){ return f(,,9,); }", 16),
    ("default hole call default", "I64 g(I64 v){ return v*2; } I64 f(I64 a, I64 b=g(5), I64 c){ return a+b+c; } I64 main(){ return f(1,,3); }", 14),
    ("default hole recursive self-call", "I64 f(I64 x, I64 y=2, I64 z=5){ if(z==0) return x*y; return f(x,,z-1); } I64 main(){ return f(3,2); }", 6),
    ("switch numberless auto", "I64 f(I64 x){ switch(x){ case: return 0; case: return 1; case: return 2; default: return 9; } } I64 main(){ return f(0)*100+f(1)*10+f(2)+f(5); }", 21),
    ("switch numberless after explicit", "I64 f(I64 x){ switch(x){ case 10: return 100; case: return 200; case: return 300; default: return 0; } } I64 main(){ return f(10)*1+f(11)*10+f(12)+f(20); }", 2400),
    ("switch numberless after range", "I64 f(I64 x){ switch(x){ case 1...3: return 10; case: return 20; case: return 30; default: return 0; } } I64 main(){ return f(2)+f(4)*10+f(5)+f(9); }", 240),
    ("switch empty brackets", "I64 f(I64 x){ switch [] (x) { case 1: return 10; default: return 0; } } I64 main(){ return f(1)+f(2); }", 10),
    ("nested call as arg", "I64 g(I64 a, I64 b){return a+b;} I64 f(I64 x, I64 y){return x*y;} I64 main(){ return f(g(1,2), 5); }", 15),
    ("nested call as arg0 3arg", "I64 g(I64 a, I64 b){return a+b;} I64 f(I64 a, I64 b, I64 c){return a*b*c;} I64 main(){ return f(g(1,2), 5, 99); }", 1485),
    ("nested call in stack arg 6+", "I64 g(I64 a, I64 b){return a+b;} I64 f(I64 a,I64 b,I64 c,I64 d,I64 e,I64 f6,I64 g6){return a+b+c+d+e+f6+g6;} I64 main(){ return f(1,2,3,4,5,6,g(10,20)); }", 51),
    ("nested 3-level", "I64 h(I64 a, I64 b){return a*b;} I64 g(I64 a, I64 b){return a+b;} I64 f(I64 x, I64 y){return x*y;} I64 main(){ return f(g(h(1,2), 5), 99); }", 693),
    ("default in stack arg", "I64 f(I64 a,I64 b,I64 c,I64 d,I64 e,I64 f6,I64 g=200){return a+b+c+d+e+f6+g;} I64 main(){ return f(1,2,3,4,5,6); }", 221),
    ("hole in stack arg", "I64 f(I64 a,I64 b,I64 c,I64 d,I64 e,I64 f6=100,I64 g=200){return a+b+c+d+e+f6+g;} I64 main(){ return f(1,2,3,4,5,,7); }", 122),
    ("nested call with hole", "I64 g(I64 a, I64 b=2){return a+b;} I64 f(I64 x, I64 y){return x*y;} I64 main(){ return f(g(1,,), 5); }", 15),
    ("nested call with 2 holes", "I64 g(I64 a, I64 b=2, I64 c=3){return a+b+c;} I64 f(I64 x, I64 y){return x+y;} I64 main(){ return f(g(1,,), 10); }", 16),
    ("nested call trailing hole", "I64 g(I64 a, I64 b=2){return a+b;} I64 f(I64 x, I64 y){return x*y;} I64 main(){ return f(g(1,), 5); }", 15),
    ("default is a call", "I64 g(I64 x){return x+1;} I64 f(I64 x, I64 y=g(5)){return x+y;} I64 main(){ return f(1,); }", 7),
    ("all defaults 0 args", "I64 f(I64 a=1, I64 b=2){return a+b;} I64 main(){ return f(); }", 3),
    ("hole before call-default", "I64 g(I64 x){return x+1;} I64 f(I64 x, I64 y, I64 z=g(5)){return x+y+z;} I64 main(){ return f(1,2,,); }", 9),
]


def build(tmp):
    exe = os.path.join(tmp, "holyd_run.exe" if os.name == "nt" else "holyd_run")
    cmd = ["gcc", "-O1", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-DWUBU_HOSTED",
           "-include", "wubu_gnu_compat.h", "-I.", "-Icompat/win32",
           "-I../WuBuOS/src/jit", "-I../WuBuOS/src/runtime", "-lm", "-o", exe]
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
        for name, src, want in PROGRAMS:
            path = os.path.join(tmp, "prog.hc")
            with open(path, "w") as f:
                f.write(src)
            r = subprocess.run([exe, path], capture_output=True, text=True,
                               cwd=tmp, timeout=60)
            got = (r.stdout + r.stderr).strip().splitlines()
            got = got[0] if got else "<crashed rc=%d>" % r.returncode
            ok = got == str(want)
            passed += ok
            failed += not ok
            if not ok or verbose:
                print(f"  {'ok  ' if ok else 'FAIL'} prog:{name:20s} got={got} want={want}")
        total = len(CASES) + len(PROGRAMS)
        print(f"=== holyc_exec: {passed} passed, {failed} failed (of {total}) ===")
        return 0 if failed == 0 else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
