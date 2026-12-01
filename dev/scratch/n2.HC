I64 F(I64 x,I64 y)
{
  switch (x) {
  case 1:
    while (y) {
      switch (y) {
      case 2:
	y=3;
      }
    }
    break;
  }
  return y;
}
