I64 g(I64 x){ I64 r=0; switch(x){ case 0...2: r=1; break; case 3: r=2; break; default: r=9; } return r; } I64 main(){ return g(1)*10+g(3)*10+g(9); }
