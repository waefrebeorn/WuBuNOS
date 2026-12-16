I64 f(I64 x){ switch(x){ case 1: switch(x){ case 1: return 111; default: return 11; } default: return 22; } } I64 main(){ return f(1)*1+f(9); }
