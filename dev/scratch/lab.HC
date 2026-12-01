I64 F(I64 x)
{
  while (TRUE) {
    while (x) {
 cont:
      switch (x) {
      case 1:
	goto cont;
      }
    }
  }
  return x;
}
