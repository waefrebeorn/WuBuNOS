I64 g1(I64 a){return a+1;} I64 (*fp1)(I64)=g1; I64 main(){ return (*fp1)(41); }
