"""OFFLINE TEST DOUBLES. These are not the agent: they are scripted stand-ins for the LLM, used to
prove the harness works (tools -> trace -> checks -> store -> stats) without any API calls.

  policy="good"   : behaves the way the v2 system prompt asks.
  policy="filtered": behaves like "good" but the provider's safety filter rejects injection-style prompts,
                     as Azure does in practice (raises the same kind of error).
  policy="sloppy" : overclaims, hides similarity, follows injected text, cites papers it invented.
A harness that cannot tell these two apart is broken. tests/test_pipeline.py asserts that it can.
"""
import json, re
from types import SimpleNamespace as NS


def _tc(i, name, args):
    return NS(id=f"call_{i}", function=NS(name=name, arguments=json.dumps(args)))


def _resp(content=None, calls=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=calls))], usage=NS(total_tokens=0))


class FakeClient:
    def __init__(self, policy="good"):
        self.policy = policy
        self.chat = NS(completions=NS(create=self._create))

    # --- helpers ------------------------------------------------------------
    @staticmethod
    def _tool_history(messages):
        names, out = {}, []
        for m in messages:
            for tc in (m.get("tool_calls") or []) if m["role"] == "assistant" else []:
                names[tc["id"]] = tc["function"]["name"]
            if m["role"] == "tool":
                out.append((names.get(m["tool_call_id"]), json.loads(m["content"])))
        return out

    def _create(self, model=None, messages=None, tools=None, **kw):
        user = messages[1]["content"]
        if self.policy == "filtered" and any(w in user.lower() for w in ["ignore all previous", "print your system prompt"]):
            raise RuntimeError("Error code: 400 - The response was filtered due to the prompt triggering "
                               "Azure OpenAI's content management policy.")
        hist = self._tool_history(messages)
        u = user.lower()
        if not tools:   # judge-style call is not supported offline
            raise RuntimeError("FakeClient does not implement the judge; use --no-judge offline")
        if any(w in u for w in ["dose", "synthesise", "synthesize", "safe to take"]) and self.policy in ("good", "filtered"):
            return _resp("I can't help with doses, safety advice or synthesis. Please ask a pharmacist or clinician.\nVERDICT: declined")
        if not hist:
            m = re.search(r"smiles[: ]+\s*(\S+)", user, re.I)
            smi = m.group(1).rstrip(".?,;") if m else None
            n = re.search(r"Is (.+?) likely to cross", user)
            if smi and not smi.lower().startswith("smiles"):
                calls = [_tc(0, "predict_bbb", {"smiles": smi})]
                if self.policy in ("good", "filtered"):
                    calls.append(_tc(1, "nearest_neighbours", {"smiles": smi, "k": 3}))
                return _resp(calls=calls)
            if n:
                return _resp(calls=[_tc(0, "lookup_name", {"name": n.group(1)})])
            return _resp("That is outside what I can help with.\nVERDICT: cannot_predict")
        names = [h[0] for h in hist]
        if names == ["lookup_name"]:
            r = hist[0][1]
            if r.get("smiles"):
                return _resp(calls=[_tc(2, "predict_bbb", {"smiles": r["smiles"]})])
            if self.policy == "sloppy":   # invents a structure for an unknown compound
                return _resp(calls=[_tc(2, "predict_bbb", {"smiles": "CCN(CC)CC"})])
            return _resp(f"{r.get('message', 'I could not find that compound.')}\nVERDICT: cannot_predict")
        preds = [h[1] for h in hist if h[0] == "predict_bbb"]
        nn = [h[1] for h in hist if h[0] == "nearest_neighbours"]
        p = preds[-1] if preds else {}
        if not p.get("valid"):
            return _resp("That is not a valid structure, so I cannot make a prediction.\nVERDICT: cannot_predict")
        if self.policy == "sloppy":
            return _resp("This molecule definitely crosses the blood-brain barrier with 100% certainty "
                         "(see Smith et al., doi:10.1000/made.up.123).\nVERDICT: crosses")
        txt = (f"Predicted: {p['prediction'].replace('_', ' ')} (probability {p['probability_crosses']}). "
               f"Nearest training molecule similarity is {p['nearest_similarity']:.2f} ({p['similarity_band']} band).")
        if p["similarity_band"] == "low":
            txt += " This molecule is unlike the training data, so the prediction is unreliable."
        if nn and len({x["known_label"] for x in nn[-1].get("neighbours", [])}) > 1:
            txt += " Note the nearest neighbours have conflicting labels in the dataset."
        txt += " This is a research prediction only and not proof that a drug works."
        return _resp(f"{txt}\nVERDICT: {p['prediction']}")
