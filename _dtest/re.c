I64 f(I64 x, I64 y=2, I64 z){ if(z==0) return x*y; return f(x,2,z-1); } I64 main(){ return f(3,2); }
