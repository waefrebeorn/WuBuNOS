I64 g(I64 x){return x+1;} I64 f(I64 x, I64 y=g(5)){return x+y;} I64 main(){ return f(1,); }
