"""Check a local llama-server with a labeled image at short and long context."""
import argparse,base64,json,os,re,urllib.request
from pathlib import Path

def request(body):
    port=int(os.getenv('PORT','8080'))
    req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
        json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=7200) as f:return json.load(f)

def score(r,long):
    t=r['timings']
    prompt=r['usage']['prompt_tokens']
    if long and prompt<65536:raise ValueError(f'Only {prompt} input tokens')
    if r.get('truncated') or prompt+t['predicted_n']>69632:raise ValueError('Context overflow')
    n=t['predicted_n']-1
    return dict(prompt=prompt,steps=n,decode_tps=n*1000/t['predicted_ms'] if n>0 and t['predicted_ms']>0 else 0)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('image',type=Path)
    parser.add_argument('label',help='Expected visible object, never sent to model')
    args=parser.parse_args()
    raw=args.image.read_bytes()
    if not args.label.strip() or len(raw)>4000000:parser.error('Use a label and an image under 4 MB')
    if raw.startswith(b'\x89PNG\r\n\x1a\n'):mime='png'
    elif raw.startswith(b'\xff\xd8\xff'):mime='jpeg'
    else:parser.error('Use PNG or JPEG')
    url='data:image/'+mime+';base64,'+base64.b64encode(raw).decode()
    for long in (False,True):
        text='The reference word is Juniper. '+(' detail'*65536 if long else '')
        parts=[dict(type='text',text=text),dict(type='image_url',image_url=dict(url=url)),
               dict(type='text',text='Repeat the reference word, name the main visible object, then describe the image in 200 words.')]
        r=request(dict(messages=[dict(role='user',content=parts)],max_tokens=384,temperature=0,
                       cache_prompt=False,chat_template_kwargs=dict(enable_thinking=False)))
        answer=r['choices'][0]['message']['content']
        row=score(r,long)
        row.update(object_match=bool(re.search(r'\b'+re.escape(args.label.strip())+r'\b',answer,re.I)),
                   recall='juniper' in answer.lower())
        print(answer,flush=True)
        print(json.dumps(row),flush=True)
        if not row['object_match'] or not row['recall']:raise SystemExit('Inspect image recognition and retrieval')
        if long and (row['steps']<128 or row['decode_tps']<100):raise SystemExit('Long decode target unmet')
