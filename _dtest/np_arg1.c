I64 g(I64 a, I64 b){return a+b;} I64 calls[1]; I64 main(){ calls[0]=g; return calls[0](3, g(1,2)); }
