I64 h(I64 a, I64 b){return a*b;} I64 g(I64 a, I64 b){return a+b;} I64 f(I64 x, I64 y){return x*y;} I64 main(){ return f(g(h(1,2), 5), 99); }
