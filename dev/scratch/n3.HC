I64 F(I64 x,I64 y)
{
  while (y) {
    switch (y) {
    case 1:
    case 2:
      if (x) {
	y=1;
      } else {
	y=2;
      }
      goto cont;
    }
 cont:
    y=0;
  }
  return y;
}
