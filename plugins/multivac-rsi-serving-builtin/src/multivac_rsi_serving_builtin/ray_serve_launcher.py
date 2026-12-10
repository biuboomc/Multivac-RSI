"""In-pod Ray Serve deployment launcher for ManagedRayServeService.

Boots a local single-node Ray cluster + Ray Serve HTTP proxy on ``--host:--port``,
places a native ``@serve.deployment`` actor (GPU actor when ``--num-gpus > 0``,
CPU actor when ``--num-gpus == 0``), loads the staged HuggingFace checkpoint
with ``transformers``, and serves via Starlette ``Request``/``JSONResponse``
(avoiding FastAPI/Pydantic ``cloudpickle`` issues in ``@serve.ingress``):

* ``GET /health`` -> Ray Serve readiness & version metadata
* ``GET /v1/models`` -> OpenAI model card with ``max_model_len == context_length``
* ``POST /tokenize`` -> exact token count using the served checkpoint tokenizer
* ``POST /v1/chat/completions`` -> strict prompt bound (HTTP 400 when
  ``prompt_tokens > context_length``, zero truncation) and exact ``max_tokens``
  enforcement.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import tempfile
import time
import uuid


def _render_messages(tokenizer, messages: list[dict], chat_template_kwargs: dict | None = None) -> str:
    """Render OpenAI-style chat messages using the checkpoint's chat template."""
    normalized = []
    for msg in messages:
        role = msg.get('role') or 'user'
        content = msg.get('content')
        if content is None:
            content = ''
        elif isinstance(content, list):
            content = '\n'.join(
                part.get('text', '') for part in content if isinstance(part, dict) and part.get('type') == 'text'
            )
        reasoning = msg.get('reasoning_content') or msg.get('reasoning')
        tool_calls = msg.get('tool_calls')
        entry = {'role': role, 'content': str(content)}
        if isinstance(reasoning, str) and reasoning:
            entry['content'] = (reasoning + '\n' + entry['content']).strip()
        if tool_calls:
            entry['tool_calls'] = tool_calls
        if msg.get('tool_call_id'):
            entry['tool_call_id'] = msg['tool_call_id']
        normalized.append(entry)

    kwargs = dict(chat_template_kwargs or {})
    if getattr(tokenizer, 'chat_template', None):
        try:
            return tokenizer.apply_chat_template(
                normalized, tokenize=False, add_generation_prompt=True, **kwargs
            )
        except Exception:
            simple = [{'role': m['role'], 'content': m['content']} for m in normalized]
            return tokenizer.apply_chat_template(simple, tokenize=False, add_generation_prompt=True)
    parts = [f"{m['role']}: {m['content']}" for m in normalized]
    parts.append('assistant:')
    return '\n'.join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Managed Ray Serve launcher')
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--served-model-name', required=True)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--context-length', type=int, required=True)
    parser.add_argument('--num-gpus', type=int, default=1)
    parser.add_argument('--num-cpus', type=int, default=4)
    parser.add_argument('--num-replicas', type=int, default=1)
    parser.add_argument('--max-ongoing-requests', type=int, default=1)
    parser.add_argument('--dtype', default='auto')
    args = parser.parse_args(argv)

    import ray
    from ray import serve
    from starlette.responses import JSONResponse

    ray_tmp = tempfile.mkdtemp(prefix=f'r-{args.port}-', dir='/tmp')
    os.environ.setdefault('RAY_AUTH_MODE', 'disabled')
    os.environ.setdefault('RAY_DEDUP_LOGS', '0')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ['HOME'] = ray_tmp

    ray.init(
        num_cpus=max(2, args.num_cpus),
        num_gpus=max(0, args.num_gpus),
        object_store_memory=256 * 1024 * 1024,
        include_dashboard=False,
        _temp_dir=ray_tmp,
        ignore_reinit_error=True,
    )
    serve.start(http_options={'host': args.host, 'port': args.port})

    actor_gpus = (args.num_gpus / args.num_replicas) if args.num_gpus > 0 else 0
    actor_cpus = max(1, (args.num_cpus - 1) // max(1, args.num_replicas))

    @serve.deployment(
        num_replicas=args.num_replicas,
        max_ongoing_requests=args.max_ongoing_requests,
        ray_actor_options={'num_gpus': actor_gpus, 'num_cpus': actor_cpus},
    )
    class ChatDeployment:
        def __init__(self, model_path: str, served_name: str, context_len: int, dtype_name: str, use_gpu: bool):
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.served_name = served_name
            self.context_len = int(context_len)
            self.ray_version = ray.__version__
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
            if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            dtype_map = {
                'bfloat16': torch.bfloat16,
                'float16': torch.float16,
                'float32': torch.float32,
            }
            if dtype_name == 'auto':
                torch_dtype = torch.bfloat16 if (use_gpu and torch.cuda.is_available()) else torch.float32
            else:
                torch_dtype = dtype_map[dtype_name]

            self.device = 'cuda' if (use_gpu and torch.cuda.is_available()) else 'cpu'
            if use_gpu and self.device != 'cuda':
                raise RuntimeError('Ray Serve GPU actor expected CUDA but torch.cuda.is_available() is False')

            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch_dtype,
                trust_remote_code=False,
            )
            self.model.to(self.device)
            self.model.eval()
            self.created = int(time.time())

        def _tokenize_payload(self, body: dict) -> list[int] | None:
            if 'messages' in body:
                rendered = _render_messages(
                    self.tokenizer, body['messages'], body.get('chat_template_kwargs')
                )
                return self.tokenizer.encode(rendered, add_special_tokens=False)
            if 'prompt' in body:
                return self.tokenizer.encode(str(body['prompt']), add_special_tokens=True)
            return None

        async def __call__(self, request):
            import torch

            path = request.url.path.rstrip('/') or '/'
            method = request.method.upper()

            if method == 'GET' and path == '/health':
                return JSONResponse({
                    'status': 'ok',
                    'ray_version': self.ray_version,
                    'device': self.device,
                    'model': self.served_name,
                })

            if method == 'GET' and path == '/v1/models':
                return JSONResponse({
                    'object': 'list',
                    'data': [{
                        'id': self.served_name,
                        'object': 'model',
                        'created': self.created,
                        'owned_by': 'ray_serve',
                        'max_model_len': self.context_len,
                        'device': self.device,
                        'ray_version': self.ray_version,
                    }],
                })

            if method == 'POST' and path == '/tokenize':
                body = await request.json()
                if body.get('model') and body['model'] != self.served_name:
                    return JSONResponse({'error': {'message': 'unknown model'}}, status_code=404)
                ids = self._tokenize_payload(body)
                if ids is None:
                    return JSONResponse({'error': {'message': 'tokenize requires messages or prompt'}}, status_code=400)
                return JSONResponse({'tokens': ids, 'count': len(ids), 'max_model_len': self.context_len})

            if method == 'POST' and path == '/v1/chat/completions':
                body = await request.json()
                if body.get('model') != self.served_name:
                    return JSONResponse({'error': {'message': 'unknown model'}}, status_code=404)
                messages = body.get('messages')
                if not isinstance(messages, list) or not messages:
                    return JSONResponse({'error': {'message': 'messages must be a non-empty list'}}, status_code=400)
                max_tokens = body.get('max_tokens')
                if max_tokens is None:
                    max_tokens = 256
                if type(max_tokens) is not int or max_tokens < 1:
                    return JSONResponse({'error': {'message': 'max_tokens must be a positive integer'}}, status_code=400)

                ids = self._tokenize_payload(body)
                prompt_tokens = len(ids or [])
                if prompt_tokens > self.context_len:
                    return JSONResponse(
                        {
                            'error': {
                                'message': (
                                    f'This model maximum context length is {self.context_len} tokens. '
                                    f'However, your messages resulted in {prompt_tokens} tokens.'
                                ),
                                'type': 'invalid_request_error',
                            }
                        },
                        status_code=400,
                    )

                input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
                attention_mask = torch.ones_like(input_ids)
                temperature = float(body.get('temperature') or 0.0)
                do_sample = temperature > 0.0
                gen_kwargs = {
                    'max_new_tokens': max_tokens,
                    'do_sample': do_sample,
                    'pad_token_id': self.tokenizer.pad_token_id,
                }
                if do_sample:
                    gen_kwargs['temperature'] = temperature
                    if body.get('top_p') is not None:
                        gen_kwargs['top_p'] = float(body['top_p'])

                with torch.inference_mode():
                    out = self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
                new_tokens = out[0][prompt_tokens:]
                completion_tokens = int(new_tokens.shape[0])
                text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
                finish_reason = 'length' if completion_tokens >= max_tokens else 'stop'

                return JSONResponse({
                    'id': 'chatcmpl-' + uuid.uuid4().hex[:12],
                    'object': 'chat.completion',
                    'created': int(time.time()),
                    'model': self.served_name,
                    'choices': [{
                        'index': 0,
                        'message': {'role': 'assistant', 'content': text},
                        'finish_reason': finish_reason,
                    }],
                    'usage': {
                        'prompt_tokens': prompt_tokens,
                        'completion_tokens': completion_tokens,
                        'total_tokens': prompt_tokens + completion_tokens,
                    },
                })

            return JSONResponse({'error': {'message': 'not found'}}, status_code=404)

    handle = ChatDeployment.bind(
        args.model_path,
        args.served_model_name,
        args.context_length,
        args.dtype,
        args.num_gpus > 0,
    )
    serve.run(handle, name='managed_driver', route_prefix='/')

    stopping = False

    def _stop(_signum=None, _frame=None):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    sys.stderr.write(
        f'[ray-serve-launcher] ready ray={ray.__version__} model={args.served_model_name} '
        f'context={args.context_length} listen={args.host}:{args.port}\n'
    )
    sys.stderr.flush()
    try:
        while not stopping:
            time.sleep(1.0)
    finally:
        try:
            serve.shutdown()
        except Exception:
            pass
        try:
            ray.shutdown()
        except Exception:
            pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
