I64 g(I64 a, I64 b){return a+b;} I64 f(I64 a,I64 b,I64 c,I64 d,I64 e,I64 f6,I64 g6,I64 h6){return a+b+c+d+e+f6+g6+h6;} I64 main(){ return f(g(1,2),3,4,5,6,7,8,g(10,20)); }
