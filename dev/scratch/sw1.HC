U0 F(I64 x) {
  switch (x) {
    case 1:
    case 2:
      x++;
      break;
    case 3:
      if (x > 0) {
        x = 0;
      } else {
        x = 1;
      }
      goto cont;
    default:
      x--;
  }
cont:
  x = x;
}
