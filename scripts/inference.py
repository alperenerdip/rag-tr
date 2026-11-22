import json
import httpx
from httpx_sse import connect_sse
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from pydantic_core import from_json
#input Query * session id randomint ile üretilir. kullanıcıdan username istenir ardından prompt. bir şekilde terminalin kapanmamasını sağla
timeout = httpx.Timeout(read=30.0, connect=5.0, write=None, pool=None)

body = {
    "query": {
        "prompt": "nedir bu yöntemler kısaca bahseder misin?"
    },
    "user_name": "fenti",
    "session_id": "78902311"
}

with httpx.Client(timeout=timeout) as client:
    with connect_sse(client, "POST", "http://localhost:8989/rag", json=body) as event_source:
        with Live() as l:
            t = ""
            for sse in event_source.iter_sse():
                if sse.event == "token":
                    t += sse.data
                    text = from_json(t, allow_partial="trailing-strings")
                    try:
                        ans = text["answer"]
                        md = Markdown(ans)
                        panel = Panel(md)
                        l.update(panel)
                    except:
                        continue