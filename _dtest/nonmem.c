typedef I64 (*fn)(I64,I64); typedef struct { fn fp; } S; I64 g(I64 a, I64 b){return a+b;} I64 main(){ S s; s.fp=g; return s.fp(3,5); }
