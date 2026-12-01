I64 ICAdd(I64 a,I64 b,I64 c,I64 d){return 0;}
I64 OptFree(I64 a){return 0;}
I64 PrsKeyWord(I64 x){return 0;}
I64 PrsStmt(I64 a,I64 b){return 0;}
CCmpCtrl *cc;
I64 tmpi_start,lb_fwd_case;
U0 PrsSwitch2(CCmpCtrl *cc,I64 try_cnt)
{
  CSubSwitch *tmpss;
  I64 tmpi_jmp;
	  while (cc->token && cc->token!='}') {
	    switch (PrsKeyWord(cc)) {
	      case KW_END:
		OptFree(tmpi_jmp);
		goto sw_sub_end;
	      case KW_START:
	      case KW_CASE:
	      case KW_DFT:
		if (cc->coc.coc_head.last==tmpi_start) {
		  OptFree(tmpi_jmp);
		  tmpss->lb_start=NULL;
		} else {
		  ICAdd(cc,IC_RET,0,0);
		  ICAdd(cc,IC_LABEL,lb_fwd_case,0);
		  ICAdd(cc,IC_SUB_CALL,tmpss->lb_start,0);//In case fall-thru
		}
		goto sw_cont;
	      default:
		PrsStmt(cc,try_cnt);
	    }
	  }
}
