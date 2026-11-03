"""Bound a reviewed single-sequence serving deployment, never arbitrary API models.

An operator must supply independent deployment/negative-test evidence. Receipt
validation binds the selected endpoint/model/context to that evidence; it cannot
authenticate an arbitrary user's file or prove a remote server is honest.

Nothing this plugin checks is particular to one serving library. It reads a
receipt for an OpenAI-compatible chat endpoint whose prompt bound and
completion bound were verified against the running server, and it admits the
subset of the chat API that bound covers. It was registered as
``vllm-reviewed-context`` and lived in a module named after vLLM, which read as
a claim that a second implementation would need a bounds plugin of its own; it
would not. The registered name stays, because run configurations select it and
a rename would break them, and the neutral name ``reviewed-context-bound`` is
registered alongside it for the same code.

Two receipt schemas are therefore accepted. ``rsiplat.vllm_context_bound.v1``
is what the vLLM implementation has always written and still writes -- a
receipt is evidence an operator may already have reviewed and stored, so its
bytes are left alone -- and ``rsiplat.reviewed_context_bound.v1`` is the
neutral name an implementation added after the split writes.
"""
import hashlib
import json
from pathlib import Path

#: Receipt schemas this plugin accepts, newest name first. The two describe the
#: same document; only the first implementation's name is in the older one.
RECEIPT_SCHEMAS = ('rsiplat.reviewed_context_bound.v1', 'rsiplat.vllm_context_bound.v1')


def unique_object(pairs):
    value={}
    for key,item in pairs:
        if key in value:raise ValueError('duplicate request or receipt field')
        value[key]=item
    return value


class ReviewedContextBound:
    def __init__(self,driver,receipt,receipt_sha256):
        raw=Path(receipt).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=receipt_sha256:raise ValueError('deployment evidence digest differs')
        proof=json.loads(raw,object_pairs_hook=unique_object)
        if driver.kind!='local_serve' or driver.api_protocol!='chat_completions':
            raise ValueError('a reviewed context bound requires a local chat-completions driver')
        if driver.output_limit_parameter not in {'max_tokens','max_completion_tokens'}:
            raise ValueError('unsupported output limit dialect')
        if (proof.get('schema_version') not in RECEIPT_SCHEMAS
                or proof.get('base_url')!=driver.base_url or proof.get('model')!=driver.model
                or proof.get('single_sequence_prompt_limit_verified') is not True
                or proof.get('completion_limit_verified') is not True):
            raise ValueError('deployment evidence does not cover the selected driver')
        context=proof.get('max_model_len')
        if type(context) is not int or context<1:raise ValueError('invalid enforced model context')
        # Evidence must reference the immutable implementation and actual
        # negative-test artifact. Their contents are reviewed by the operator;
        # the plugin verifies their frozen identities, not their scientific claim.
        for name in ('implementation','negative_test'):
            evidence=proof.get(name)
            if not isinstance(evidence,dict) or set(evidence)!={'path','sha256'}:
                raise ValueError('missing independent deployment evidence')
            path=Path(evidence['path'])
            if not path.is_absolute() or hashlib.sha256(path.read_bytes()).hexdigest()!=evidence['sha256']:
                raise ValueError('deployment evidence artifact differs')
        self.driver=driver;self.context=context
        self.reasoning_replay=proof.get('reasoning_text_replay_verified') is True
        self.reasoning_alias_replay=proof.get('reasoning_alias_text_replay_verified') is True

    def capabilities(self):
        return {'version':'rsiplat.driver_bound.v1','enforced_total_tokens':True,
            'protocols':['chat_completions'],'evidence_kind':'operator-reviewed-single-sequence'}

    def bound_request(self,operation,payload):
        if operation!='/chat/completions':raise ValueError('unsupported reviewed operation')
        request=json.loads(payload,object_pairs_hook=unique_object)
        if not isinstance(request,dict) or request.get('model')!=self.driver.model:
            raise ValueError('request model differs from reviewed deployment')
        # Restrict to the reviewed chat API. In particular, n/best_of, embeddings,
        # truncation overrides and server-side multi-step tools are not admitted.
        allowed={'model','messages','tools','tool_choice','parallel_tool_calls','stream','stream_options',
            'max_tokens','max_completion_tokens','temperature','top_p','top_k','min_p','seed',
            'frequency_penalty','presence_penalty','repetition_penalty','stop','logprobs','top_logprobs','user','store'}
        if set(request)-allowed:raise ValueError('request feature is outside reviewed bounds')
        if 'store' in request and request['store'] is not False:
            raise ValueError('stored server-side state is not covered by this adapter')
        messages=request.get('messages')
        if not isinstance(messages,list) or not messages or any(not isinstance(m,dict) for m in messages):
            raise ValueError('a single chat sequence is required')
        # This first adapter covers textual messages/function tools only.
        for message in messages:
            if set(message)-{'role','content','name','tool_call_id','tool_calls','function_call','reasoning_content','reasoning'}:
                raise ValueError('unsupported chat message feature')
            for field,verified in (('reasoning_content',self.reasoning_replay),('reasoning',self.reasoning_alias_replay)):
                if field in message:
                    if message.get('role')!='assistant' or not isinstance(message[field],str):
                        raise ValueError('reasoning replay requires assistant text')
                    if not verified:
                        raise ValueError('reasoning replay is not covered by deployment evidence')
            if message.get('content') is not None and not isinstance(message['content'],str):
                raise ValueError('multimodal input is not covered by this adapter')
        tools=request.get('tools',[])
        if not isinstance(tools,list) or any(not isinstance(t,dict) or t.get('type')!='function' for t in tools):
            raise ValueError('server-side tools are not covered by this adapter')
        parameter=self.driver.output_limit_parameter
        if ({'max_tokens','max_completion_tokens'}&set(request))!={parameter}:
            raise ValueError('an explicit unique output allowance is required')
        output=request[parameter]
        if type(output) is not int or output<1:raise ValueError('invalid output allowance')
        # Conservative total, intentionally not a token estimate or a replacement
        # for generation allowance. The independently reviewed server bounds
        # prompt tokens by context and completion tokens by the unchanged field.
        return self.context+output


def create(*,driver,receipt,receipt_sha256):
    return ReviewedContextBound(driver,receipt,receipt_sha256)
