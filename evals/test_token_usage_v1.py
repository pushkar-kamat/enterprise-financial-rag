"""Offline tests: no LangChain providers, external calls or real data."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from financial_rag.llm.usage import observed_invoke, read_usage

def main():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"usage.jsonl"
        def stub(response):
            return lambda:SimpleNamespace(invoke=lambda _:response)
        resp=SimpleNamespace(content="PRIVATE ANSWER",usage_metadata={
            "input_tokens":100,"output_tokens":20,"total_tokens":120,
            "input_token_details":{"cache_read":10},"output_token_details":{"reasoning":5}},
            response_metadata={"model_name":"synthetic"})
        assert observed_invoke(stub(resp),"PRIVATE PROMPT",provider="gemini",
            model="test",request_id="r1",log_path=path) is resp
        raw=SimpleNamespace(response_metadata={"token_usage":{"prompt_tokens":30,"completion_tokens":4,"total_tokens":34}})
        assert read_usage(raw)["input_tokens"]==30
        assert read_usage(SimpleNamespace())["total_tokens"] is None
        assert read_usage(SimpleNamespace(usage_metadata={"input_tokens":2,"output_tokens":3}))["total_tokens"]==5
        assert read_usage(SimpleNamespace(usage_metadata={"input_tokens":2,"output_tokens":3,"total_tokens":10}))["total_consistent"] is False
        def fail():
            raise TimeoutError("PRIVATE FAILURE")
        try:
            observed_invoke(fail,"PRIVATE PROMPT",provider="gemini",model="test",
                            request_id="r2",log_path=path)
        except TimeoutError:
            pass
        else:
            raise AssertionError("Provider exception swallowed")
        observed_invoke(stub(raw),"PRIVATE PROMPT",provider="groq",model="test",
                        request_id="r2",attempt=2,log_path=path)
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows)==3 and rows[1]["status"]=="error"
        assert rows[1]["request_id"]==rows[2]["request_id"]
        assert rows[1]["total_tokens"] is None and rows[2]["total_tokens"]==34
        assert "PRIVATE" not in path.read_text()
        print("PASS: normalized usage, fallback metadata, missing usage, inconsistent totals, error propagation, fallback correlation, no content logged")
        print("No API calls made.")
if __name__=="__main__":
    main()
