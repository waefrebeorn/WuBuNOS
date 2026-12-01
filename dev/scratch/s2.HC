U0 G(I64 *cc)
{
  switch (cc) {
  case 1:
    break;
  }
 sw_sub_end:
  if (cc!='}') {
    LexExcept(cc,"Missing '}' at ");
  }
}
