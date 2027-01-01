import json
from unittest.mock import patch
from io import BytesIO
import solve

def run():
    for mode,suffix in [('ledger','Question: Test question'),('audit','original constraints'),('integer','one integer'),('choice','one letter A through J'),('general','Answer directly.'),('short','Question: Test question')]:
        result={'choices':[{'message':{'content':'FINAL 42'},'finish_reason':'stop'}]}
        with patch.object(solve,'urlopen',return_value=BytesIO(json.dumps(result).encode())) as send:
            assert solve.solve('Test question',mode,384,8080)==('FINAL 42','stop')
            send.assert_called_once()
            req=send.call_args.args[0]
            body=json.loads(req.data)
            assert req.full_url=='http://127.0.0.1:8080/v1/chat/completions'
            assert ('grammar' in body)==(mode=='ledger')
            assert 'tools' not in body and body['temperature']==0 and body['max_tokens']==384
            assert len(body['messages'])==1 and suffix in body['messages'][0]['content']
    print('Single request, no tools, all formats passed')
    for effort in ('off','low','high','xhigh'):
        for limit in (192,384,1024,2048,4096,8192,16384,-1):
            req=solve.request_body('sample','short',limit,effort)
            assert req['chat_template_kwargs']=={'enable_thinking':effort!='off','reasoning_effort':effort}
            assert req.get('max_tokens',-1)==limit and ('max_tokens' in req)==(limit!=-1)
            assert 'reasoning_budget_tokens' not in req and 'tools' not in req
    for limit in (0,-2,131073,False):
        try:solve.request_body('sample','short',limit)
        except ValueError:pass
        else:raise AssertionError(limit)
    for question,level,budget in [('What is 7 * 8?', 'off',384),('How far do I travel in an hour?', 'low',2048),
                                  ('Combine 4, 2, 7, 8 using multiplication.','high',8192),
                                  ('Prove the identity.','xhigh',16384)]:
        req=solve.request_body(question,'integer',None,'auto')
        assert req['chat_template_kwargs']['reasoning_effort']==level
        assert req['max_tokens']==budget and 'stream' not in req
        if level!='off':assert req['reasoning_budget_tokens']<budget
        assert 'reasoning_budget_tokens' not in solve.request_body(question,'integer',-1,'auto')
        if level!='off':
            assert req['reasoning_budget_tokens']==budget-min(1024,budget//4)
        with patch.object(solve,'urlopen',return_value=BytesIO(json.dumps(result).encode())) as send:
            assert solve.solve(question,'integer',None,8080,'auto')==('FINAL 42','stop')
            send.assert_called_once()
            assert json.loads(send.call_args.args[0].data)==req
    result['choices'][0]['finish_reason']='length'
    result['choices'][0]['message']['content']=None
    with patch.object(solve,'urlopen',return_value=BytesIO(json.dumps(result).encode())):
        assert solve.solve('Prove this','integer',64,8080,'auto')==('','length')
    print('Effort, budgets and incomplete generation checks passed')

if __name__=='__main__':run()
