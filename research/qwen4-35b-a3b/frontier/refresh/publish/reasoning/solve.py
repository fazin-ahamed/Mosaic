"""Unaided math. One prompt to the running local Mosaic server."""
import argparse
import json
import os
import re
import sys
from pathlib import Path
from urllib.request import Request,urlopen

formats={'general':'','integer':' End with a separate line FINAL followed by one integer, no punctuation.',
         'choice':' End with a separate line FINAL followed by one letter A through J, no punctuation.'}

def prompt(question,mode):
    if not question.strip():raise ValueError('Missing question')
    if mode=='audit':
        return (question.strip()+'\nSolve by hand. Define the quantity and constraints first. '
                'Keep a compact ledger of intermediate values, one equation per step. '
                'Check the result against the original constraints and correct any error. '
                'Use plain arithmetic notation. No code or tools.'+formats['integer'])
    if mode in ('short','ledger'):
        return Path(__file__).with_name('short.txt').read_text().strip().replace('{question}',question.strip())
    return question.strip()+'\nAnswer directly.'+formats[mode]

# Use prompt structure only. Never evaluate the expression or inspect an answer.
def choose_effort(question):
    text=question.strip()
    if re.fullmatch(r'(?i)(?:what is |calculate |compute )?-?\d{1,4}\s*[-+*/×÷]\s*\d{1,4}[?.]?',text):
        return 'off'
    if len(text)>1200 or re.search(r'\b(prove|disprove|proof|derive|demonstrate rigorously)\b',text,re.I):
        return 'xhigh'
    if len(text)>96 or '\n' in text or len(re.findall(r'\d+',text))>=4:
        return 'high'
    return 'low'

def request_body(question,mode,limit=None,effort='off'):
    adaptive=effort=='auto'
    if adaptive:effort=choose_effort(question)
    if effort not in ('off','low','high','xhigh'):raise ValueError('Unknown effort level')
    if mode=='ledger' and effort!='off':raise ValueError('Ledger grammar requires thinking off')
    if limit is None:
        limit={'off':192 if mode=='short' else 384,'low':2048,'high':8192,'xhigh':16384}[effort]
    if type(limit)!=int or (limit!=-1 and not 1<=limit<=131072):raise ValueError('Use 1..131072 or unlimited')
    body=dict(model=os.environ.get('MOSAIC_MODEL','default_model'),
              messages=[dict(role='user',content=prompt(question,mode))],
              temperature=0,seed=42,cache_prompt=False,
              chat_template_kwargs=dict(enable_thinking=effort!='off',reasoning_effort=effort))
    if limit!=-1:body['max_tokens']=limit
    if mode=='ledger':
        body['grammar']=r"""root ::= work "\nFINAL " "-"? [0-9]{1,24}
work ::= [ -~]{1,100} ("\n" [ -~]{1,100}){0,2}"""
    if adaptive and effort!='off' and limit!=-1:
        # One generation. Reserve room for a final answer.
        body.update(reasoning_budget_tokens=limit-min(1024,(limit+3)//4))
    return body

def send(url,body):
    return urlopen(Request(url,json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=86400)

def solve(question,mode,limit,port,effort='off'):
    body=request_body(question,mode,limit,effort)
    url=f'http://127.0.0.1:{port}/v1/chat/completions'
    with send(url,body) as stream:
        choice=json.load(stream)['choices'][0]
    return choice['message'].get('content') or '',choice['finish_reason']

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--format',choices=[*formats,"short","audit","ledger"],default='general')
    parser.add_argument('--effort',choices=['auto','off','low','high','xhigh'],default='off')
    parser.add_argument('--tokens',type=lambda s:-1 if s=='unlimited' else int(s),metavar='N|unlimited')
    parser.add_argument('question',nargs='?')
    args=parser.parse_args()
    port=int(os.environ.get('PORT','8080'))
    if not 1<=port<=65535:parser.error('Check port')
    question=args.question if args.question is not None else sys.stdin.read()
    try:text,finish=solve(question,args.format,args.tokens,port,args.effort)
    except ValueError as exc:parser.error(str(exc))
    print(text)
    if finish!='stop':raise SystemExit(f'Incomplete generation ({finish})')
