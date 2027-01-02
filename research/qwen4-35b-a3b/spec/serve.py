"""Local, lease-bound adapter for Studio's single greedy text stream."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import hmac
import json
import os
import threading
import time


def timings(row):
    return dict(prompt_n=row["input_tokens"],predicted_n=len(row["tokens"]),cache_n=0,
                predicted_ms=row["decode_s"]*1000,predicted_per_second=row["tok_s"])


def serve(port,lease,parent,complete,render,decode,window=8192):
    key="Bearer "+lease.read_text().strip()
    if len(key)!=71 or not 0<port<=65535:
        raise ValueError("Invalid local lease")
    alive=lambda: lease.exists() and parent.exists()
    done=threading.Event()
    def watch():
        while not done.wait(.25):
            if not alive() and not done.wait(.5):
                os._exit(0)
    threading.Thread(target=watch,daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        timeout=5

        def log_message(self,*args):
            pass

        def reply(self,data,status=200):
            body=json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def allowed(self):
            if alive() and hmac.compare_digest(self.headers.get("Authorization","").encode(),key.encode()):
                return True
            self.reply({"error":"Unauthorized"},401)
            return False

        def do_GET(self):
            if not self.allowed(): return
            if self.path=="/props":
                self.reply(dict(build_info="Mosaic DFlash2",context=window,greedy=True))
            else:
                self.reply({},404)

        def do_POST(self):
            if not self.allowed(): return
            chat=self.path=="/v1/chat/completions"
            try:
                size=int(self.headers.get("Content-Length","0"))
                if not 0<size<=1048576: raise ValueError()
                body=json.loads(self.rfile.read(size))
                if not isinstance(body,dict): raise ValueError()
                if self.path=="/apply-template":
                    return self.reply(dict(prompt=render(body["messages"])))
                if not chat and self.path!="/completion": return self.reply({},404)
                if body.get("temperature")!=0 or "response_format" in body or "tools" in body:
                    return self.reply({"error":{"message":"Choose Balanced for sampling or tools."}},400)
                text=render(body["messages"]) if chat else body["prompt"]
                limit=body["max_tokens" if chat else "n_predict"]
                if not isinstance(text,str) or type(limit)!=int or not 2<=limit<=min(window//2,8192):
                    raise ValueError()
            except (KeyError,ValueError,TypeError,RuntimeError,IndexError):
                return self.reply({"error":{"message":"Use plain text messages and a valid output length."}},400)
            started=False
            sent=""
            tokens=[]
            def event(item):
                nonlocal started
                if not started:
                    self.send_response(200)
                    self.send_header("Content-Type","text/event-stream")
                    self.end_headers()
                    started=True
                data=json.dumps(item) if isinstance(item,dict) else item
                self.wfile.write(("data: "+data+"\n\n").encode())
            def emit(ids):
                nonlocal sent
                tokens.extend(ids)
                text=decode(tokens)
                # An incomplete UTF-8 codepoint may straddle two token blocks.
                if text.endswith("\ufffd") or text==sent: return
                if not text.startswith(sent): raise RuntimeError("Non-prefix text")
                event({"choices":[{"delta":{"content":text[len(sent):]}}]})
                sent=text
            try:
                row=complete(text,limit,emit=emit if chat else None)
                if not chat:
                    return self.reply(dict(content=row["text"],tokens=row["tokens"],stop_type=row["stop"],
                                           truncated=False,timings=timings(row),speculation=row["speculation"]))
                if not row["text"].startswith(sent): raise RuntimeError("Non-prefix text")
                n=len(row["tokens"])
                event(dict(choices=[dict(delta=dict(content=row["text"][len(sent):]),
                                         finish_reason="stop" if row["stop"]=="eos" else "length")],
                           timings=timings(row),usage=dict(completion_tokens=n,total_tokens=n+row["input_tokens"])))
                event("[DONE]")
            except (BrokenPipeError,ConnectionResetError):
                return
            except ValueError as exc:
                if not started: self.reply({"error":{"message":str(exc)}},400)
            except Exception as exc:
                print("DFlash2 verifier stopped:",exc,flush=True)
                # Never continue from an incomplete target transaction.
                os._exit(5)

    try:
        with HTTPServer(("127.0.0.1",port),Handler) as server:
            server.timeout=.1
            maintain=getattr(complete,"maintain",None)
            checked=time.monotonic()
            while alive():
                server.handle_request()
                if maintain and alive() and time.monotonic()-checked>=1.:
                    maintain()
                    checked=time.monotonic()
    finally:
        done.set()
