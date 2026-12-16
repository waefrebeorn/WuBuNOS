I64 g(I64 a, I64 b){return a+b;} I64 (*fp)(I64,I64)=g; I64 main(){ return (*fp)(3,5); }
