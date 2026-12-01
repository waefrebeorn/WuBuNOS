I64 F(I64 x)
{
  if (x=='(')
    x=1;
  else if (x=='[')
    x=2;
  return x;
}
