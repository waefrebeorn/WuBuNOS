I64 fib(I64 n, I64 a=0, I64 b=1){ if(n==0) return a; return fib(n-1, b, a+b); } I64 main(){ return fib(10); }
