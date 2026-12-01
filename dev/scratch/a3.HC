I64 F(I64 *p)
{
  if (p->use_cnt<3)
    p=NULL;
  return 0;
}
