I64 g(I64 a, I64 b=5){ return a+b; } I64 f(I64 x){ return g(x,,); } I64 main(){ return f(1); }
