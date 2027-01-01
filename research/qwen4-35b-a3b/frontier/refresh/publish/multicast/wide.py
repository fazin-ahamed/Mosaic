import hashlib,sys
from pathlib import Path
source=Path(sys.argv[1])/'common/speculative.cpp'
assert hashlib.sha256(source.read_bytes()).hexdigest()=='281b25159dc02dc7d10be506874fba3ebbde0a2743775681a8b2472913aaf16b'
s=source.read_text()
k=s.index('struct common_speculative_impl_draft_mtp')
a,b=s[:k],s[k:]
b=b.replace('mosaic_policy mosaic_second;', 'mosaic_policy mosaic_second;\n    mosaic_width width_policy;',1)
anchor='void draft(common_speculative_draft_params_vec & dparams) override {'
b=b.replace(anchor,anchor+'\n        width_policy.begin();',1)
anchor='if (n_seq==1 && !chain_heads && !is_mem_shared && params.n_max==2'
b=b.replace(anchor,'''if (width_policy.enabled && n_seq==1 && !chain_heads && !is_mem_shared &&
                        params.n_max==3 && params.n_min<=2 && result.size()==2 && cur_p->size>=2 &&
                        width_policy.stop(cur_p->data[0].logit-cur_p->data[1].logit)) {
                    drafting[seq_id]=false;
                    n_drafting--;
                    continue;
                }
                '''+anchor,1)
b=b.replace('mosaic_second.update(n_accepted);','mosaic_second.update(n_accepted);\n        width_policy.observe(n_accepted);',1)
assert b.count('width_policy.')==4
Path(sys.argv[2] if len(sys.argv)>2 else source).write_text(a.replace('#include "policy.h"','#include "policy.h"\n#include <cstdio>\n'+Path(__file__).with_name('wide.h').read_text())+b)
