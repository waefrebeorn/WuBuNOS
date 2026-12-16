I64 g0(){return 42;} I64 (*fp0)(void)=g0; I64 main(){ return (*fp0)(); }
