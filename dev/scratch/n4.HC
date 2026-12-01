I64 F(I64 x,I64 y)
{
  switch (x) {
  case 1:
    if (x==y) {
      y=1;
    } else {
      y=2;
    }
    goto cont;
  }
 cont:
  y=0;
  return y;
}
