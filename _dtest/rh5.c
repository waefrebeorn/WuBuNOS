I64 g(I64 a, I64 b=5){return a+b;} I64 f(I64 x, I64 d){ if(d<=0) return x; I64 h = g(x,,); return f(h, d-1); } I64 main(){ return f(1,2); }
