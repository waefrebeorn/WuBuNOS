I64 f(I64 x){ switch(x){ case 1...3: if(x==2) return 200; return 100; case 4...6: return 300; default: return 0; } } I64 main(){ return f(2)*1+f(5)*10+f(9); }
