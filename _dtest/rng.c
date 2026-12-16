I64 f(I64 x){ switch(x){ case 1...3: return 100; case 4...6: return 200; default: return 0; } } I64 main(){ return f(2)+f(5); }
