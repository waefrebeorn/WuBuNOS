I64 F(I64 *p)
{
  if (!Bt(&p->flags,Cf_EXTERN))
    p=NULL;
  return 0;
}
