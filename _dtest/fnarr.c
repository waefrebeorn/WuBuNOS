typedef I64 (*fn)(I64,I64); fn calls[1]; I64 g(I64 a, I64 b){return a+b;} I64 main(){ calls[0]=g; return calls[0](3,5); }
