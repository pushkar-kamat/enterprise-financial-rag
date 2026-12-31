"""Offline orchestration tests using real guard and synthetic retrieval/provider."""
import json
import unittest
import importlib.util
import os
import sys
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from fastapi import HTTPException
from backend import guarded_rag as stage

class Tests(unittest.TestCase):
    def setUp(self):
        self.allowed={1,2}
        self.user=SimpleNamespace(id=1)
        self.calls=[]
        self.points=[SimpleNamespace(payload={
            "document_id":1 if i<8 else 2,
            "document":f"policy-{1 if i<8 else 2}.docx",
            "chunk_id":i+1,"section":"Policy",
            "text":f"• The policy control number {i+1} requires documented approval."
        }) for i in range(12)]
    def retrieve(self,q,allowed,k):
        self.calls.append(("retrieve",set(allowed),k))
        return self.points
    def permitted(self,db,uid):
        self.assertEqual(uid,1)
        return set(self.allowed)
    def scorer(self,q,rows):
        self.calls.append(("rerank",len(rows)))
        return list(range(len(rows)))
    def invoke(self,msg):
        self.calls.append(("invoke",msg))
        return json.dumps({"status":"answer","evidence_ids":["E001"],"missing_fields":[]})
    def answer(self,**kwargs):
        args={"retrieve":self.retrieve,"permitted":self.permitted,"scorer":self.scorer,"invoke":self.invoke}
        args.update(kwargs)
        return stage.answer_guarded("What is the policy control?",self.user,None,**args)
    def assert_http(self,status,**kwargs):
        with self.assertRaises(HTTPException) as exc:
            self.answer(**kwargs)
        self.assertEqual(exc.exception.status_code,status)
    def test_merge_exact_budget_and_order(self):
        rows=stage.payloads(self.points,self.allowed)
        out=stage.merge_ranked(rows,list(range(12)))
        self.assertEqual([r["chunk_id"] for r in out],[1,2,3,4,5,12,11,10,9,8])
    def test_positive_full_provenance(self):
        r=self.answer()
        self.assertEqual(self.calls[0],("retrieve",{1,2},50))
        self.assertEqual(self.calls[1],("rerank",12))
        self.assertEqual(r["document_ids"],[1,2])
        self.assertIn("[Source 1]",r["answer"])
        self.assertEqual(len(r["sources"].splitlines()),10)
        self.assertFalse(r["cached"])
    def test_no_acl_no_retrieval(self):
        self.allowed.clear()
        r=self.answer()
        self.assertFalse(self.calls)
        self.assertEqual(r["document_ids"],[])
    def test_empty_retrieval_no_rerank(self):
        self.points=[]
        self.assertEqual(self.answer()["provider"],"authorization")
        self.assertEqual(len(self.calls),1)
    def test_unauthorized_result_rejected_before_rerank(self):
        self.allowed={1}
        self.assert_http(503)
        self.assertEqual(len(self.calls),1)
    def test_missing_acl_identity_rejected(self):
        self.points[0].payload.pop("document_id")
        self.assert_http(503)
        self.assertEqual(len(self.calls),1)
    def test_revocation_after_retrieval(self):
        def retrieve(*args):
            result=self.retrieve(*args)
            self.allowed.remove(2)
            return result
        self.assert_http(403,retrieve=retrieve)
        self.assertEqual(len(self.calls),1)
    def test_revocation_during_rerank(self):
        def scorer(*args):
            result=self.scorer(*args)
            self.allowed.remove(2)
            return result
        self.assert_http(403,scorer=scorer)
        self.assertEqual(len(self.calls),2)
    def test_revocation_during_generation(self):
        def invoke(*args):
            raw=self.invoke(*args)
            self.allowed.remove(2)
            return raw
        self.assert_http(403,invoke=invoke)
        self.assertEqual(len(self.calls),3)
    def test_provider_error_generic(self):
        def invoke(_): raise RuntimeError("DO_NOT_LEAK")
        with self.assertRaises(HTTPException) as exc:
            self.answer(invoke=invoke)
        self.assertEqual(exc.exception.status_code,503)
        self.assertNotIn("DO_NOT_LEAK",exc.exception.detail)
    def test_invalid_schema_rejected(self):
        r=self.answer(invoke=lambda _: '{"status":"answer","evidence_ids":["BAD"],"missing_fields":[]}')
        self.assertEqual(r["answer"],stage.guard.SAFE_REFUSAL)
    def test_invalid_scores(self):
        self.assert_http(503,scorer=lambda q,r:[float("nan")]*len(r))
        self.assertEqual(len(self.calls),1)
    def test_duplicate_identity(self):
        self.points.append(self.points[0])
        self.assert_http(503)
        self.assertEqual(len(self.calls),1)
    def test_route_flag_dispatch(self):
        from types import ModuleType
        fake={}
        def stub(name,**attrs):
            m=ModuleType(name);m.__dict__.update(attrs);fake[name]=m
        stub("qdrant_client")
        stub("qdrant_client.models",Filter=object,FieldCondition=object,MatchAny=object)
        stub("backend.document_acl",permitted_document_ids=self.permitted)
        stub("financial_rag.embeddings.model",embedding_model=None)
        stub("financial_rag.llm.router",generate_response=lambda _: self.fail("Legacy generation unexpectedly invoked"))
        stub("financial_rag.rag.pipeline",build_rag_prompt=None,format_context=None)
        stub("financial_rag.vectorstore.qdrant",COLLECTION_NAME="test",qdrant_client=None)
        path=Path(__file__).resolve().parents[1]/"backend/authorized_rag.py"
        spec=importlib.util.spec_from_file_location("_staging_route_test",path)
        module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,fake):
            spec.loader.exec_module(module)
        with patch.dict(os.environ,{"FINANCIAL_RAG_GUARDED_MODE":"0"}), patch.object(module,"retrieve_authorized",return_value=[]), patch.object(stage,"answer_guarded") as guarded:
            self.assertEqual(module.answer_for_user("q",self.user,None)["provider"],"authorization")
            guarded.assert_not_called()
        with patch.dict(os.environ,{"FINANCIAL_RAG_GUARDED_MODE":"1"}), patch.object(stage,"answer_guarded",return_value={"provider":"staging"}) as guarded:
            self.assertEqual(module.answer_for_user("q",self.user,None)["provider"],"staging")
            guarded.assert_called_once()
        with patch.dict(os.environ,{"FINANCIAL_RAG_GUARDED_MODE":"invalid"}):
            with self.assertRaises(HTTPException) as exc:
                module.answer_for_user("q",self.user,None)
            self.assertEqual(exc.exception.status_code,503)
    def test_schema_matches_guard(self):
        schema=stage.selection_schema()
        self.assertEqual(set(schema["required"]),{"status","evidence_ids","missing_fields"})
        self.assertFalse(schema["additionalProperties"])

if __name__=="__main__":
    unittest.main(verbosity=2)
