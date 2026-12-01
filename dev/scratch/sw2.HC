I64 F(I64 x)
{
  switch (x) {
  case 1 ... 3:
    return 10;
  }
  return 0;
}
