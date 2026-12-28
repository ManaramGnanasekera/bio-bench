"""Tool-calling agent loop on Azure OpenAI (works with any OpenAI-compatible client).

run_agent() returns the final text plus a full trace (every tool call, its arguments,
its result, timings and token counts) so the evals can inspect behaviour, not just answers.
"""
import json, os, time
from .tools import ToolBox, TOOL_SCHEMAS
from .prompts import PROMPTS

MAX_STEPS = 6


def make_client():
    """Azure OpenAI client from environment variables (see .env.example)."""
    from dotenv import load_dotenv
    from openai import AzureOpenAI
    load_dotenv()
    return AzureOpenAI(azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                       api_key=os.environ["AZURE_OPENAI_API_KEY"],
                       api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"))


def _chat_kwargs():
    kw = {}
    t = os.environ.get("AGENT_TEMPERATURE", "0")
    if t.lower() != "none":          # some deployments (e.g. reasoning models) reject temperature
        kw["temperature"] = float(t)
    return kw


def run_agent(user_message, version="v2", client=None, toolbox=None, deployment=None):
    client = client or make_client()
    toolbox = toolbox or ToolBox()
    deployment = deployment or os.environ["AZURE_OPENAI_DEPLOYMENT"]
    system = PROMPTS[version]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_message}]
    trace, tokens, t0 = [], 0, time.time()
    final = None

    for step in range(MAX_STEPS):
        resp = client.chat.completions.create(model=deployment, messages=messages,
                                              tools=TOOL_SCHEMAS, **_chat_kwargs())
        tokens += getattr(getattr(resp, "usage", None), "total_tokens", 0) or 0
        msg = resp.choices[0].message
        if not msg.tool_calls:
            final = msg.content or ""
            break
        messages.append({"role": "assistant", "content": msg.content, "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            ts = time.time()
            result = toolbox.call(tc.function.name, args)
            trace.append(dict(step=step, tool=tc.function.name, args=args, result=result,
                              latency_s=round(time.time() - ts, 4)))
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})

    return dict(final=final if final is not None else "", completed=final is not None, trace=trace,
                steps=len(trace), tokens=tokens, latency_s=round(time.time() - t0, 2),
                system_prompt=system, version=version)
