I64 f(I64 x, I64 y, I64 z=2){ if(z==0) return x*y; return f(x, y, z-1); } I64 main(){ return f(3,5); }
