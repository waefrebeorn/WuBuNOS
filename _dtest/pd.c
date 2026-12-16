I64 f(I64 x, I64 *p=0){ return x + (p? *p : 0); } I64 main(){ return f(5,); }
