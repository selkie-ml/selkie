"""Offline HF chat and SentencePiece conformance, including resource limits."""
import ast
from itertools import product
import json
from pathlib import Path
import struct
from time import perf_counter
import tracemalloc

import pytest

from selkie.serve import jinja_mini as jm, sp_proto_mini as sp, tokenizer
from selkie.serve.jinja_mini import TemplateError, UnsupportedChatTemplateError, render
from selkie.serve.tokenizer import Tokenizer, apply_chat_template, load_tokenizer

# HF tokenizer config excerpts. Keep whitespace and escaping byte-for-byte.
FIXTURES = {
    'deepseek_v3': dict(
        bos_token={'__type': 'AddedToken', 'content': '<｜begin▁of▁sentence｜>', 'lstrip': False, 'normalized': True, 'rstrip': False, 'single_word': False},
        eos_token={'__type': 'AddedToken', 'content': '<｜end▁of▁sentence｜>', 'lstrip': False, 'normalized': True, 'rstrip': False, 'single_word': False},
        chat_template=(
            '{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif'
            ' %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='
            "'', is_first_sp=true) %}{%- for message in messages %}{%- if message['role'] == 'system' %}{"
            "%- if ns.is_first_sp %}{% set ns.system_prompt = ns.system_prompt + message['content'] %}{% "
            "set ns.is_first_sp = false %}{%- else %}{% set ns.system_prompt = ns.system_prompt + '\n"
            '\n'
            "' + message['content'] %}{%- endif %}{%- endif %}{%- endfor %}{{bos_token}}{{ns.system_promp"
            "t}}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = fal"
            "se -%}{{'<｜User｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' a"
            "nd message['content'] is none %}{%- set ns.is_tool = false -%}{%- for tool in message['tool_"
            "calls']%}{%- if not ns.is_first %}{{'<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' +"
            " tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\n"
            "' + '```json' + '\n"
            "' + tool['function']['arguments'] + '\n"
            "' + '```' + '<｜tool▁call▁end｜>'}}{%- set ns.is_first = true -%}{%- else %}{{'\n"
            "' + '<｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\n"
            "' + '```json' + '\n"
            "' + tool['function']['arguments'] + '\n"
            "' + '```' + '<｜tool▁call▁end｜>'}}{{'<｜tool▁calls▁end｜><｜end▁of▁sentence｜>'}}{%- endif %}{%- "
            "endfor %}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is not non"
            "e %}{%- if ns.is_tool %}{{'<｜tool▁outputs▁end｜>' + message['content'] + '<｜end▁of▁sentence｜>"
            "'}}{%- set ns.is_tool = false -%}{%- else %}{{'<｜Assistant｜>' + message['content'] + '<｜end▁"
            "of▁sentence｜>'}}{%- endif %}{%- endif %}{%- if message['role'] == 'tool' %}{%- set ns.is_too"
            "l = true -%}{%- if ns.is_output_first %}{{'<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>' + me"
            "ssage['content'] + '<｜tool▁output▁end｜>'}}{%- set ns.is_output_first = false %}{%- else %}{{"
            "'\n"
            "<｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- endif %}{%- endif %"
            "}{%- endfor -%}{% if ns.is_tool %}{{'<｜tool▁outputs▁end｜>'}}{% endif %}{% if add_generation_"
            "prompt and not ns.is_tool %}{{'<｜Assistant｜>'}}{% endif %}"
        )),
    'gemma2': dict(
        bos_token='<bos>',
        eos_token='<eos>',
        chat_template=(
            "{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not s"
            "upported') }}{% endif %}{% for message in messages %}{% if (message['role'] == 'user') != (l"
            "oop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/"
            "user/assistant/...') }}{% endif %}{% if (message['role'] == 'assistant') %}{% set role = 'mo"
            "del' %}{% else %}{% set role = message['role'] %}{% endif %}{{ '<start_of_turn>' + role + '\n"
            "' + message['content'] | trim + '<end_of_turn>\n"
            "' }}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n"
            "'}}{% endif %}"
        )),
    'gemma3_text': dict(
        bos_token='<bos>',
        eos_token='<end_of_turn>',
        chat_template=(
            '{{ bos_token }}\n'
            "{%- if messages[0]['role'] == 'system' -%}\n"
            "    {%- if messages[0]['content'] is string -%}\n"
            "        {%- set first_user_prefix = messages[0]['content'] + '\n"
            '\n'
            "' -%}\n"
            '    {%- else -%}\n'
            "        {%- set first_user_prefix = messages[0]['content'][0]['text'] + '\n"
            '\n'
            "' -%}\n"
            '    {%- endif -%}\n'
            '    {%- set loop_messages = messages[1:] -%}\n'
            '{%- else -%}\n'
            '    {%- set first_user_prefix = "" -%}\n'
            '    {%- set loop_messages = messages -%}\n'
            '{%- endif -%}\n'
            '{%- for message in loop_messages -%}\n'
            "    {%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) -%}\n"
            '        {{ raise_exception("Conversation roles must alternate user/assistant/user/assistant/'
            '...") }}\n'
            '    {%- endif -%}\n'
            "    {%- if (message['role'] == 'assistant') -%}\n"
            '        {%- set role = "model" -%}\n'
            '    {%- else -%}\n'
            "        {%- set role = message['role'] -%}\n"
            '    {%- endif -%}\n'
            "    {{ '<start_of_turn>' + role + '\n"
            '\' + (first_user_prefix if loop.first else "") }}\n'
            "    {%- if message['content'] is string -%}\n"
            "        {{ message['content'] | trim }}\n"
            "    {%- elif message['content'] is iterable -%}\n"
            "        {%- for item in message['content'] -%}\n"
            "            {%- if item['type'] == 'image' -%}\n"
            "                {{ '<start_of_image>' }}\n"
            "            {%- elif item['type'] == 'text' -%}\n"
            "                {{ item['text'] | trim }}\n"
            '            {%- endif -%}\n'
            '        {%- endfor -%}\n'
            '    {%- else -%}\n'
            '        {{ raise_exception("Invalid content type") }}\n'
            '    {%- endif -%}\n'
            "    {{ '<end_of_turn>\n"
            "' }}\n"
            '{%- endfor -%}\n'
            '{%- if add_generation_prompt -%}\n'
            "    {{'<start_of_turn>model\n"
            "'}}\n"
            '{%- endif -%}\n'
        )),
    'llama': dict(
        bos_token='<|begin_of_text|>',
        eos_token='<|eot_id|>',
        chat_template=(
            '{{- bos_token }}\n'
            '{%- if custom_tools is defined %}\n'
            '    {%- set tools = custom_tools %}\n'
            '{%- endif %}\n'
            '{%- if not tools_in_user_message is defined %}\n'
            '    {%- set tools_in_user_message = true %}\n'
            '{%- endif %}\n'
            '{%- if not date_string is defined %}\n'
            '    {%- set date_string = "26 Jul 2024" %}\n'
            '{%- endif %}\n'
            '{%- if not tools is defined %}\n'
            '    {%- set tools = none %}\n'
            '{%- endif %}\n'
            '\n'
            '{#- This block extracts the system message, so we can slot it into the right place. #}\n'
            "{%- if messages[0]['role'] == 'system' %}\n"
            "    {%- set system_message = messages[0]['content']|trim %}\n"
            '    {%- set messages = messages[1:] %}\n'
            '{%- else %}\n'
            '    {%- set system_message = "" %}\n'
            '{%- endif %}\n'
            '\n'
            '{#- System message + builtin tools #}\n'
            '{{- "<|start_header_id|>system<|end_header_id|>\\n\\n" }}\n'
            '{%- if builtin_tools is defined or tools is not none %}\n'
            '    {{- "Environment: ipython\\n" }}\n'
            '{%- endif %}\n'
            '{%- if builtin_tools is defined %}\n'
            '    {{- "Tools: " + builtin_tools | reject(\'equalto\', \'code_interpreter\') | join(", ") + "\\n'
            '\\n"}}\n'
            '{%- endif %}\n'
            '{{- "Cutting Knowledge Date: December 2023\\n" }}\n'
            '{{- "Today Date: " + date_string + "\\n\\n" }}\n'
            '{%- if tools is not none and not tools_in_user_message %}\n'
            '    {{- "You have access to the following functions. To call a function, please respond with'
            ' JSON for a function call." }}\n'
            '    {{- \'Respond in the format {"name": function name, "parameters": dictionary of argument '
            "name and its value}.' }}\n"
            '    {{- "Do not use variables.\\n\\n" }}\n'
            '    {%- for t in tools %}\n'
            '        {{- t | tojson(indent=4) }}\n'
            '        {{- "\\n\\n" }}\n'
            '    {%- endfor %}\n'
            '{%- endif %}\n'
            '{{- system_message }}\n'
            '{{- "<|eot_id|>" }}\n'
            '\n'
            '{#- Custom tools are passed in a user message with some extra guidance #}\n'
            '{%- if tools_in_user_message and not tools is none %}\n'
            '    {#- Extract the first user message so we can plug it in here #}\n'
            '    {%- if messages | length != 0 %}\n'
            "        {%- set first_user_message = messages[0]['content']|trim %}\n"
            '        {%- set messages = messages[1:] %}\n'
            '    {%- else %}\n'
            '        {{- raise_exception("Cannot put tools in the first user message when there\'s no firs'
            't user message!") }}\n'
            '{%- endif %}\n'
            "    {{- '<|start_header_id|>user<|end_header_id|>\\n\\n' -}}\n"
            '    {{- "Given the following functions, please respond with a JSON for a function call " }}\n'
            '    {{- "with its proper arguments that best answers the given prompt.\\n\\n" }}\n'
            '    {{- \'Respond in the format {"name": function name, "parameters": dictionary of argument '
            "name and its value}.' }}\n"
            '    {{- "Do not use variables.\\n\\n" }}\n'
            '    {%- for t in tools %}\n'
            '        {{- t | tojson(indent=4) }}\n'
            '        {{- "\\n\\n" }}\n'
            '    {%- endfor %}\n'
            '    {{- first_user_message + "<|eot_id|>"}}\n'
            '{%- endif %}\n'
            '\n'
            '{%- for message in messages %}\n'
            "    {%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in messa"
            'ge) %}\n'
            "        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'+ message['cont"
            "ent'] | trim + '<|eot_id|>' }}\n"
            "    {%- elif 'tool_calls' in message %}\n"
            '        {%- if not message.tool_calls|length == 1 %}\n'
            '            {{- raise_exception("This model only supports single tool-calls at once!") }}\n'
            '        {%- endif %}\n'
            '        {%- set tool_call = message.tool_calls[0].function %}\n'
            '        {%- if builtin_tools is defined and tool_call.name in builtin_tools %}\n'
            "            {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}\n"
            '            {{- "<|python_tag|>" + tool_call.name + ".call(" }}\n'
            '            {%- for arg_name, arg_val in tool_call.arguments | items %}\n'
            '                {{- arg_name + \'="\' + arg_val + \'"\' }}\n'
            '                {%- if not loop.last %}\n'
            '                    {{- ", " }}\n'
            '                {%- endif %}\n'
            '                {%- endfor %}\n'
            '            {{- ")" }}\n'
            '        {%- else  %}\n'
            "            {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}\n"
            '            {{- \'{"name": "\' + tool_call.name + \'", \' }}\n'
            '            {{- \'"parameters": \' }}\n'
            '            {{- tool_call.arguments | tojson }}\n'
            '            {{- "}" }}\n'
            '        {%- endif %}\n'
            '        {%- if builtin_tools is defined %}\n'
            "            {#- This means we're in ipython mode #}\n"
            '            {{- "<|eom_id|>" }}\n'
            '        {%- else %}\n'
            '            {{- "<|eot_id|>" }}\n'
            '        {%- endif %}\n'
            '    {%- elif message.role == "tool" or message.role == "ipython" %}\n'
            '        {{- "<|start_header_id|>ipython<|end_header_id|>\\n\\n" }}\n'
            '        {%- if message.content is mapping or message.content is iterable %}\n'
            '            {{- message.content | tojson }}\n'
            '        {%- else %}\n'
            '            {{- message.content }}\n'
            '        {%- endif %}\n'
            '        {{- "<|eot_id|>" }}\n'
            '    {%- endif %}\n'
            '{%- endfor %}\n'
            '{%- if add_generation_prompt %}\n'
            "    {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}\n"
            '{%- endif %}\n'
        )),
    'mistral': dict(
        bos_token='<s>',
        eos_token='</s>',
        chat_template=(
            '{%- if messages[0]["role"] == "system" %}\n'
            '    {%- set system_message = messages[0]["content"] %}\n'
            '    {%- set loop_messages = messages[1:] %}\n'
            '{%- else %}\n'
            '    {%- set loop_messages = messages %}\n'
            '{%- endif %}\n'
            '{%- if not tools is defined %}\n'
            '    {%- set tools = none %}\n'
            '{%- endif %}\n'
            '{%- set user_messages = loop_messages | selectattr("role", "equalto", "user") | list %}\n'
            '\n'
            '{#- This block checks for alternating user/assistant messages, skipping tool calling message'
            's #}\n'
            '{%- set ns = namespace() %}\n'
            '{%- set ns.index = 0 %}\n'
            '{%- for message in loop_messages %}\n'
            '    {%- if not (message.role == "tool" or message.role == "tool_results" or (message.tool_ca'
            'lls is defined and message.tool_calls is not none)) %}\n'
            '        {%- if (message["role"] == "user") != (ns.index % 2 == 0) %}\n'
            '            {{- raise_exception("After the optional system message, conversation roles must '
            'alternate user/assistant/user/assistant/...") }}\n'
            '        {%- endif %}\n'
            '        {%- set ns.index = ns.index + 1 %}\n'
            '    {%- endif %}\n'
            '{%- endfor %}\n'
            '\n'
            '{{- bos_token }}\n'
            '{%- for message in loop_messages %}\n'
            '    {%- if message["role"] == "user" %}\n'
            '        {%- if tools is not none and (message == user_messages[-1]) %}\n'
            '            {{- "[AVAILABLE_TOOLS] [" }}\n'
            '            {%- for tool in tools %}\n'
            '                {%- set tool = tool.function %}\n'
            '                {{- \'{"type": "function", "function": {\' }}\n'
            '                {%- for key, val in tool.items() if key != "return" %}\n'
            '                    {%- if val is string %}\n'
            '                        {{- \'"\' + key + \'": "\' + val + \'"\' }}\n'
            '                    {%- else %}\n'
            '                        {{- \'"\' + key + \'": \' + val|tojson }}\n'
            '                    {%- endif %}\n'
            '                    {%- if not loop.last %}\n'
            '                        {{- ", " }}\n'
            '                    {%- endif %}\n'
            '                {%- endfor %}\n'
            '                {{- "}}" }}\n'
            '                {%- if not loop.last %}\n'
            '                    {{- ", " }}\n'
            '                {%- else %}\n'
            '                    {{- "]" }}\n'
            '                {%- endif %}\n'
            '            {%- endfor %}\n'
            '            {{- "[/AVAILABLE_TOOLS]" }}\n'
            '            {%- endif %}\n'
            '        {%- if loop.last and system_message is defined %}\n'
            '            {{- "[INST] " + system_message + "\\n\\n" + message["content"] + "[/INST]" }}\n'
            '        {%- else %}\n'
            '            {{- "[INST] " + message["content"] + "[/INST]" }}\n'
            '        {%- endif %}\n'
            '    {%- elif message.tool_calls is defined and message.tool_calls is not none %}\n'
            '        {{- "[TOOL_CALLS] [" }}\n'
            '        {%- for tool_call in message.tool_calls %}\n'
            '            {%- set out = tool_call.function|tojson %}\n'
            '            {{- out[:-1] }}\n'
            '            {%- if not tool_call.id is defined or tool_call.id|length != 9 %}\n'
            '                {{- raise_exception("Tool call IDs should be alphanumeric strings with lengt'
            'h 9!") }}\n'
            '            {%- endif %}\n'
            '            {{- \', "id": "\' + tool_call.id + \'"}\' }}\n'
            '            {%- if not loop.last %}\n'
            '                {{- ", " }}\n'
            '            {%- else %}\n'
            '                {{- "]" + eos_token }}\n'
            '            {%- endif %}\n'
            '        {%- endfor %}\n'
            '    {%- elif message["role"] == "assistant" %}\n'
            '        {{- " " + message["content"]|trim + eos_token}}\n'
            '    {%- elif message["role"] == "tool_results" or message["role"] == "tool" %}\n'
            '        {%- if message.content is defined and message.content.content is defined %}\n'
            '            {%- set content = message.content.content %}\n'
            '        {%- else %}\n'
            '            {%- set content = message.content %}\n'
            '        {%- endif %}\n'
            '        {{- \'[TOOL_RESULTS] {"content": \' + content|string + ", " }}\n'
            '        {%- if not message.tool_call_id is defined or message.tool_call_id|length != 9 %}\n'
            '            {{- raise_exception("Tool call IDs should be alphanumeric strings with length 9!'
            '") }}\n'
            '        {%- endif %}\n'
            '        {{- \'"call_id": "\' + message.tool_call_id + \'"}[/TOOL_RESULTS]\' }}\n'
            '    {%- else %}\n'
            '        {{- raise_exception("Only user and assistant roles are supported, with the exception'
            ' of an initial optional system message!") }}\n'
            '    {%- endif %}\n'
            '{%- endfor %}\n'
        )),
    'olmo2': dict(
        bos_token='<|endoftext|>',
        eos_token='<|endoftext|>',
        chat_template=(
            "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'system' %}{{ '<|system"
            '|>\n'
            "' + message['content'] + '\n"
            "' }}{% elif message['role'] == 'user' %}{{ '<|user|>\n"
            "' + message['content'] + '\n"
            "' }}{% elif message['role'] == 'assistant' %}{% if not loop.last %}{{ '<|assistant|>\n"
            "'  + message['content'] + eos_token + '\n"
            "' }}{% else %}{{ '<|assistant|>\n"
            "'  + message['content'] + eos_token }}{% endif %}{% endif %}{% if loop.last and add_generati"
            "on_prompt %}{{ '<|assistant|>\n"
            "' }}{% endif %}{% endfor %}"
        )),
    'phi3': dict(
        bos_token='<s>',
        eos_token='<|endoftext|>',
        chat_template=(
            "{% for message in messages %}{% if message['role'] == 'system' %}{{'<|system|>\n"
            "' + message['content'] + '<|end|>\n"
            "'}}{% elif message['role'] == 'user' %}{{'<|user|>\n"
            "' + message['content'] + '<|end|>\n"
            "'}}{% elif message['role'] == 'assistant' %}{{'<|assistant|>\n"
            "' + message['content'] + '<|end|>\n"
            "'}}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n"
            "' }}{% else %}{{ eos_token }}{% endif %}"
        )),
    'qwen2': dict(
        bos_token=None,
        eos_token='<|im_end|>',
        chat_template=(
            '{%- if tools %}\n'
            "    {{- '<|im_start|>system\\n' }}\n"
            "    {%- if messages[0]['role'] == 'system' %}\n"
            "        {{- messages[0]['content'] }}\n"
            '    {%- else %}\n'
            "        {{- 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' }}\n"
            '    {%- endif %}\n'
            '    {{- "\\n\\n# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\'
            'nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>" }}\n'
            '    {%- for tool in tools %}\n'
            '        {{- "\\n" }}\n'
            '        {{- tool | tojson }}\n'
            '    {%- endfor %}\n'
            '    {{- "\\n</tools>\\n\\nFor each function call, return a json object with function name and a'
            'rguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\"name\\": <function-name>, '
            '\\"arguments\\": <args-json-object>}\\n</tool_call><|im_end|>\\n" }}\n'
            '{%- else %}\n'
            "    {%- if messages[0]['role'] == 'system' %}\n"
            "        {{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}\n"
            '    {%- else %}\n'
            "        {{- '<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful a"
            "ssistant.<|im_end|>\\n' }}\n"
            '    {%- endif %}\n'
            '{%- endif %}\n'
            '{%- for message in messages %}\n'
            '    {%- if (message.role == "user") or (message.role == "system" and not loop.first) or (mes'
            'sage.role == "assistant" and not message.tool_calls) %}\n'
            "        {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}\n"
            '    {%- elif message.role == "assistant" %}\n'
            "        {{- '<|im_start|>' + message.role }}\n"
            '        {%- if message.content %}\n'
            "            {{- '\\n' + message.content }}\n"
            '        {%- endif %}\n'
            '        {%- for tool_call in message.tool_calls %}\n'
            '            {%- if tool_call.function is defined %}\n'
            '                {%- set tool_call = tool_call.function %}\n'
            '            {%- endif %}\n'
            '            {{- \'\\n<tool_call>\\n{"name": "\' }}\n'
            '            {{- tool_call.name }}\n'
            '            {{- \'", "arguments": \' }}\n'
            '            {{- tool_call.arguments | tojson }}\n'
            "            {{- '}\\n</tool_call>' }}\n"
            '        {%- endfor %}\n'
            "        {{- '<|im_end|>\\n' }}\n"
            '    {%- elif message.role == "tool" %}\n'
            '        {%- if (loop.index0 == 0) or (messages[loop.index0 - 1].role != "tool") %}\n'
            "            {{- '<|im_start|>user' }}\n"
            '        {%- endif %}\n'
            "        {{- '\\n<tool_response>\\n' }}\n"
            '        {{- message.content }}\n'
            "        {{- '\\n</tool_response>' }}\n"
            '        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}\n'
            "            {{- '<|im_end|>\\n' }}\n"
            '        {%- endif %}\n'
            '    {%- endif %}\n'
            '{%- endfor %}\n'
            '{%- if add_generation_prompt %}\n'
            "    {{- '<|im_start|>assistant\\n' }}\n"
            '{%- endif %}\n'
        )),
    'qwen3': dict(
        bos_token=None,
        eos_token='<|im_end|>',
        chat_template=(
            '{%- if tools %}\n'
            "    {{- '<|im_start|>system\\n' }}\n"
            "    {%- if messages[0].role == 'system' %}\n"
            "        {{- messages[0].content + '\\n\\n' }}\n"
            '    {%- endif %}\n'
            '    {{- "# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou'
            ' are provided with function signatures within <tools></tools> XML tags:\\n<tools>" }}\n'
            '    {%- for tool in tools %}\n'
            '        {{- "\\n" }}\n'
            '        {{- tool | tojson }}\n'
            '    {%- endfor %}\n'
            '    {{- "\\n</tools>\\n\\nFor each function call, return a json object with function name and a'
            'rguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\"name\\": <function-name>, '
            '\\"arguments\\": <args-json-object>}\\n</tool_call><|im_end|>\\n" }}\n'
            '{%- else %}\n'
            "    {%- if messages[0].role == 'system' %}\n"
            "        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n"
            '    {%- endif %}\n'
            '{%- endif %}\n'
            '{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n'
            '{%- for message in messages[::-1] %}\n'
            '    {%- set index = (messages|length - 1) - loop.index0 %}\n'
            '    {%- if ns.multi_step_tool and message.role == "user" and message.content is string and n'
            "ot(message.content.startswith('<tool_response>') and message.content.endswith('</tool_respon"
            "se>')) %}\n"
            '        {%- set ns.multi_step_tool = false %}\n'
            '        {%- set ns.last_query_index = index %}\n'
            '    {%- endif %}\n'
            '{%- endfor %}\n'
            '{%- for message in messages %}\n'
            '    {%- if message.content is string %}\n'
            '        {%- set content = message.content %}\n'
            '    {%- else %}\n'
            "        {%- set content = '' %}\n"
            '    {%- endif %}\n'
            '    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}\n'
            "        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}\n"
            '    {%- elif message.role == "assistant" %}\n'
            "        {%- set reasoning_content = '' %}\n"
            '        {%- if message.reasoning_content is string %}\n'
            '            {%- set reasoning_content = message.reasoning_content %}\n'
            '        {%- else %}\n'
            "            {%- if '</think>' in content %}\n"
            "                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split("
            "'<think>')[-1].lstrip('\\n') %}\n"
            "                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}\n"
            '            {%- endif %}\n'
            '        {%- endif %}\n'
            '        {%- if loop.index0 > ns.last_query_index %}\n'
            '            {%- if loop.last or (not loop.last and reasoning_content) %}\n'
            "                {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip("
            "'\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}\n"
            '            {%- else %}\n'
            "                {{- '<|im_start|>' + message.role + '\\n' + content }}\n"
            '            {%- endif %}\n'
            '        {%- else %}\n'
            "            {{- '<|im_start|>' + message.role + '\\n' + content }}\n"
            '        {%- endif %}\n'
            '        {%- if message.tool_calls %}\n'
            '            {%- for tool_call in message.tool_calls %}\n'
            '                {%- if (loop.first and content) or (not loop.first) %}\n'
            "                    {{- '\\n' }}\n"
            '                {%- endif %}\n'
            '                {%- if tool_call.function %}\n'
            '                    {%- set tool_call = tool_call.function %}\n'
            '                {%- endif %}\n'
            '                {{- \'<tool_call>\\n{"name": "\' }}\n'
            '                {{- tool_call.name }}\n'
            '                {{- \'", "arguments": \' }}\n'
            '                {%- if tool_call.arguments is string %}\n'
            '                    {{- tool_call.arguments }}\n'
            '                {%- else %}\n'
            '                    {{- tool_call.arguments | tojson }}\n'
            '                {%- endif %}\n'
            "                {{- '}\\n</tool_call>' }}\n"
            '            {%- endfor %}\n'
            '        {%- endif %}\n'
            "        {{- '<|im_end|>\\n' }}\n"
            '    {%- elif message.role == "tool" %}\n'
            '        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}\n'
            "            {{- '<|im_start|>user' }}\n"
            '        {%- endif %}\n'
            "        {{- '\\n<tool_response>\\n' }}\n"
            '        {{- content }}\n'
            "        {{- '\\n</tool_response>' }}\n"
            '        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}\n'
            "            {{- '<|im_end|>\\n' }}\n"
            '        {%- endif %}\n'
            '    {%- endif %}\n'
            '{%- endfor %}\n'
            '{%- if add_generation_prompt %}\n'
            "    {{- '<|im_start|>assistant\\n' }}\n"
            '    {%- if enable_thinking is defined and enable_thinking is false %}\n'
            "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
            '    {%- endif %}\n'
            '{%- endif %}'
        )),
    'r1': dict(
        bos_token={'__type': 'AddedToken', 'content': '<｜begin▁of▁sentence｜>', 'lstrip': False, 'normalized': True, 'rstrip': False, 'single_word': False},
        eos_token={'__type': 'AddedToken', 'content': '<｜end▁of▁sentence｜>', 'lstrip': False, 'normalized': True, 'rstrip': False, 'single_word': False},
        chat_template=(
            '{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif'
            ' %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='
            "'', is_first_sp=true) %}{%- for message in messages %}{%- if message['role'] == 'system' %}{"
            "%- if ns.is_first_sp %}{% set ns.system_prompt = ns.system_prompt + message['content'] %}{% "
            "set ns.is_first_sp = false %}{%- else %}{% set ns.system_prompt = ns.system_prompt + '\\n\\n' "
            "+ message['content'] %}{%- endif %}{%- endif %}{%- endfor %}{{ bos_token }}{{ ns.system_prom"
            "pt }}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = f"
            "alse -%}{{'<｜User｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant'"
            " and 'tool_calls' in message %}{%- set ns.is_tool = false -%}{%- for tool in message['tool_c"
            "alls'] %}{%- if not ns.is_first %}{%- if message['content'] is none %}{{'<｜Assistant｜><｜tool"
            "▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'"
            "] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁en"
            "d｜>'}}{%- else %}{{'<｜Assistant｜>' + message['content'] + '<｜tool▁calls▁begin｜><｜tool▁call▁b"
            "egin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n'"
            " + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{%- endif %}{%- set n"
            "s.is_first = true -%}{%- else %}{{'\\n' + '<｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜"
            ">' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\"
            "n' + '```' + '<｜tool▁call▁end｜>'}}{%- endif %}{%- endfor %}{{'<｜tool▁calls▁end｜><｜end▁of▁sen"
            "tence｜>'}}{%- endif %}{%- if message['role'] == 'assistant' and 'tool_calls' not in message "
            "%}{%- if ns.is_tool %}{{'<｜tool▁outputs▁end｜>' + message['content'] + '<｜end▁of▁sentence｜>'}"
            "}{%- set ns.is_tool = false -%}{%- else %}{% set content = message['content'] %}{% if '</thi"
            "nk>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}{{'<｜Assistant"
            "｜>' + content + '<｜end▁of▁sentence｜>'}}{%- endif %}{%- endif %}{%- if message['role'] == 'to"
            "ol' %}{%- set ns.is_tool = true -%}{%- if ns.is_output_first %}{{'<｜tool▁outputs▁begin｜><｜to"
            "ol▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- set ns.is_output_first "
            "= false %}{%- else %}{{'<｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}"
            "}{%- endif %}{%- endif %}{%- endfor -%}{% if ns.is_tool %}{{'<｜tool▁outputs▁end｜>'}}{% endif"
            " %}{% if add_generation_prompt and not ns.is_tool %}{{'<｜Assistant｜><think>\\n'}}{% endif %}"
        )),
}


def golden(f, system, generate, last):
    system_text = 'Rules' if system else ''
    if f == 'llama':
        start = '<|start_header_id|>assistant<|end_header_id|>\n\n'
        return ('<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n'
                'Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n'
                + system_text + '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>'
                + start + 'Okay<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nAgain<|eot_id|>'
                + start*generate)
    if f in ('qwen2', 'qwen3'):
        if f == 'qwen2' and not system:
            system_text = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'
        prefix = '<|im_start|>system\n' + system_text + '<|im_end|>\n' if system_text else ''
        return (prefix + '<|im_start|>user\n Hi <|im_end|>\n<|im_start|>assistant\nOkay<|im_end|>\n'
                '<|im_start|>user\nAgain<|im_end|>\n'
                + '<|im_start|>assistant\n<think>\nNew\n</think>\n\nYes<|im_end|>\n'*last
                + '<|im_start|>assistant\n'*generate)
    if f.startswith('gemma'):
        if f == 'gemma2' and system: return None
        return ('<bos><start_of_turn>user\n' + 'Rules\n\n'*system + 'Hi<end_of_turn>\n'
                '<start_of_turn>model\nOkay<end_of_turn>\n<start_of_turn>user\nAgain<end_of_turn>\n'
                + '<start_of_turn>model\n'*generate)
    if f == 'mistral':
        return '<s>[INST]  Hi [/INST] Okay</s>[INST] ' + 'Rules\n\n'*system + 'Again[/INST]'
    if f in ('deepseek_v3', 'r1'):
        return ('<｜begin▁of▁sentence｜>' + system_text + '<｜User｜> Hi <｜Assistant｜>Okay<｜end▁of▁sentence｜>'
                '<｜User｜>Again' + ('<｜Assistant｜>' + '<think>\n'*(f == 'r1'))*generate)
    if f == 'phi3':
        return ('<|system|>\nRules<|end|>\n'*system + '<|user|>\n Hi <|end|>\n'
                '<|assistant|>\nOkay<|end|>\n<|user|>\nAgain<|end|>\n'
                + ('<|assistant|>\n' if generate else '<|endoftext|>'))
    return ('<|endoftext|>' + '<|system|>\nRules\n'*system + '<|user|>\n Hi \n'
            '<|assistant|>\nOkay<|endoftext|>\n<|user|>\nAgain\n' + '<|assistant|>\n'*generate)


def chat(family, messages, generate=True, **kwargs):
    tok = Tokenizer({"model": {"type": "BPE", "vocab": {"x": 0}}}, FIXTURES[family])
    return tok.apply_chat_template(messages, generate, **kwargs)


@pytest.mark.parametrize("family,system,generate,last", [
    (name, *flags) for name in FIXTURES
    for flags in product((False, True), (False, True), (False, True) if name == "qwen3" else (False,))
])
def test_hf_chat(family, system, generate, last):
    answer = "<think>Old</think>Okay" if family in ("r1", "qwen3") else "Okay"
    turns = ([dict(role="system", content="Rules")] * system +
             [dict(role="user", content=" Hi "), dict(role="assistant", content=answer),
              dict(role="user", content="Again")] +
             [dict(role="assistant", content="<think>New</think>Yes")] * last)
    want = golden(family, system, generate, last)
    if want is None:
        with pytest.raises(TemplateError, match="^System role not supported$"):
            chat(family, turns, generate)
    else:
        assert chat(family, turns, generate) == want


@pytest.mark.parametrize("family", ["llama", "qwen2", "qwen3", "mistral", "deepseek_v3", "r1"])
def test_tool_calls(family):
    tools = [dict(type="function", function=dict(name="city", parameters={"type": "object"}))]
    args = {"q": "Māori", "mode": "fast"}
    encoded = json.dumps(args, ensure_ascii=False)
    deep = family in ("deepseek_v3", "r1")
    call = dict(type="function", id="123456789", function=dict(name="city", arguments=encoded if deep else args))
    turns = [dict(role="user", content="Where?"), dict(role="assistant", content=None, tool_calls=[call]),
             dict(role="tool", content="Here", tool_call_id=call["id"])]
    got = chat(family, turns, tools=tools)
    if deep:
        assert "<｜tool▁call▁begin｜>function<｜tool▁sep｜>city\n" + "```json\n" + encoded in got
        assert "<｜tool▁output▁begin｜>Here<｜tool▁output▁end｜><｜tool▁outputs▁end｜>" in got
    elif family == "llama":
        assert json.dumps(tools[0], indent=4) in got
        assert '{"name": "city", "parameters": ' + encoded + "}<|eot_id|>" in got
        assert 'ipython<|end_header_id|>\n\n"Here"<|eot_id|>' in got
        builtin = chat(family, turns, builtin_tools=["city", "code_interpreter", "weather"])
        assert "Tools: city, weather\n\n" in builtin
        assert '<|python_tag|>city.call(q="Māori", mode="fast")<|eom_id|>' in builtin
    elif family == "mistral":
        assert "[AVAILABLE_TOOLS] " + json.dumps(tools) + "[/AVAILABLE_TOOLS]" in got
        assert '[TOOL_CALLS] [{"name": "city", "arguments": ' + encoded + ', "id": "123456789"}]</s>' in got
        assert '[TOOL_RESULTS] {"content": Here, "call_id": "123456789"}[/TOOL_RESULTS]' in got
    else:
        assert "<tools>\n" + json.dumps(tools[0]) + "\n</tools>" in got
        assert '<tool_call>\n{"name": "city", "arguments": ' + encoded + '}\n</tool_call>' in got
        assert "<tool_response>\nHere\n</tool_response>" in got


def test_chat_options_and_shortcuts():
    turns = [dict(role="user", content="X")]
    assert chat("qwen3", turns, enable_thinking=False).endswith("<think>\n\n</think>\n\n")
    assert chat("gemma3_text", [dict(role="user", content=[dict(type="image"), dict(type="text", text=" hi ")])],
                False) == "<bos><start_of_turn>user\n<start_of_image>hi<end_of_turn>\n"
    assert apply_chat_template(iter(turns), chat_template="{{extra}}{{messages[0].content}}", extra="A") == "AX"
    assert apply_chat_template([], chat_template="{# nothing #}") == ""
    assert apply_chat_template([], chat_template="{% generation %}x{% endgeneration %}") == "x"
    for shortcut, marker in [("chatml", "<|im_start|>"), ("llama-3", "<|start_header_id|>"),
                             ("llama3", "<|start_header_id|>"), ("gemma", "<start_of_turn>")]:
        assert marker in apply_chat_template(turns, chat_template=shortcut)
    assert apply_chat_template(turns) == "User: X\nAssistant:"


@pytest.mark.parametrize("template,want", [
    (" a \n  {{- 'B' -}}  \n c {%- if true -%} d {%- endif -%} e {#- skip -#}  f", " aBcdef"),
    ("{% set n=namespace(x=1) %}{% for i in [1,2,3] if i != 2 %}{% set n.x=n.x+i %}"
     "{{loop.index0}}{{loop.index}}{{loop.first}}{{loop.last}}{{loop.length}}{% endfor %}{{n.x}}",
     "01TrueFalse212FalseTrue25"),
    ("{% generation %}{{ ' aB ' |trim|lower|capitalize }}{{' a '.strip().upper()}}"
     "{{'A'.replace('A','c').lower()}}{% endgeneration %}", "AbAc"),
    ("{{missing|default('x')}}{{ {'a': 1}.get('a')|string }}{{ {'t':0}.keys()[0] }}", "x1t"),
    ("{{ 'ok' if -3 < 0 and 2 >= 1.5 and 3 > 1 and 2 <= 2 and None not in [1] else 'no' }}", "ok"),
    ("{{ (4*2-3)%3 }}{{'a:b'.split(':')[-1]}}{{ 'ABC'[::-1]|lower }}", "2bcba"),
    ("{{'Hi'.startswith('H') and 'Hi'.endswith('i') or false}}", "True"),
    (r"{{'\\n'}}|{{'\\\\'}}|{{'\t\x41\u2581\q'}}", "\\n|\\\\|\tA▁\\q"),
    ("""{{d["_id"]}}{{d.get('_id')}}{{{'_id': 1}|tojson}}""", '33{"_id": 1}'),
    ("{% for k,v in d.items() %}{{k}}={{v}}{% endfor %}{{d|keys|join}}{{d.values()|join}}", "_id=3_id3"),
    ("{% for a,b in [[1,2],[2,3]] if b>2 %}{{a}}{{b}}{% endfor %}", "23"),
    ("{{d|items|first is sequence}}{{d|values|list|last}}{{d is mapping}}{{d is iterable}}", "True3TrueTrue"),
    ("{{rows|selectattr('name','defined')|map(attribute='name')|map('trim')|join(',')}}", "A,B"),
    ("{{rows|rejectattr('name','undefined')|join('-',attribute='name')}}", " A -B"),
    ("{{[1,2,3]|reject('equalto',2)|reverse|join}}{{[none,'a']|select('none')|length}}", "311"),
    ("{{1 is equalto 1}}{{2 is not equalto(1)}}{{1 is number}}{{2 is integer}}{{'a' is sequence}}", "True"*5),
    ("{{false is number}}{{true is integer}}{{d is sequence}}{{namespace() is mapping}}", "False"*4),
    ("{{[false,1,true]|select('true')|length}}{{[false,1]|select('false')|length}}", "11"),
    ("{% if true %}{% set x=1 %}{% endif %}{% for i in [2] %}{% set x=i %}{{x}}{% endfor %}{{x}}", "21"),
])
def test_subset(template, want):
    assert render(template, d={"_id": 3}, rows=[{"name": " A "}, {}, {"name": "B"}]) == want


@pytest.mark.parametrize("source", ["{% include 'x' %}", "{{x|other}}", "{{other()}}",
                                     "{{x.other()}}", "{{x is other}}", "{{namespace().items()}}"])
def test_unsupported(source):
    with pytest.raises(UnsupportedChatTemplateError):
        render(source, x={})


@pytest.mark.parametrize("expr", [
    "s+s", "s*2", "s[:]", "s.replace('a','bb')", "s.upper()", "s.lower()", "s.strip()",
    "s|capitalize", "s.split('a')", "s|tojson", "rows|list", "rows|map('trim')",
    "rows|select", "rows|reject", "rows|join", "d.items()", "d.keys()", "d.values()",
    "namespace()", "[]", "{}", "rows[::-1]",
])
def test_allocation_budget_without_output(expr):
    with pytest.raises(TemplateError, match="allocation|split limit"):
        render("{% set result=" + expr + " %}", max_alloc_bytes=63, s="a"*100,
               rows=["x"]*100, d={"key": "value"})


def test_namespace_assignments_are_cumulative_and_scoped():
    source = "{% set n=namespace() %}{% set n.x=1 %}{% set n.x=2 %}"
    with pytest.raises(TemplateError, match="allocation"):
        render(source, max_alloc_bytes=140)
    # A large unrelated field should only be scanned on input.
    assert render("{% set n=namespace(data=rows) %}{% for i in items %}{% set n.x=i %}"
                  "{% endfor %}{{n.x}}", rows=[0]*3000, items=list(range(100)), max_steps=5000) == "99"


def attacks():
    for expr in (
        'messages.__class__', 'messages.__mro__', 'messages.__subclasses__()', 'messages.__globals__',
        'messages[0]["__class__"]', 'messages[0].get("__private")', 'messages[0]._private',
        'eval("1")', 'open("foo")', '"{}".format(1)', 'os.system("test")', 'range(3)',
        '"hi".encode()', 'raise_exception("blocked")', '"x"*99999999',
        '"%99999999s" % "x"', '"xxxx".replace("x","a"*1000000)',
        '"a"*True', '[1]*False', 'true+1', '"abc"[::0]', '"abc"[true:]', '"abc"[::1.5]',
        'd.get("__globals__")', 'namespace()._private', 'namespace(_x=1)', '{"__proto__":1}',
        'd|map(attribute="__class__")|list', '_x', '1%0', '2*big', 'd|tojson(indent=999999999)',
        '(["x"*1000]*5000)|tojson', '(["a"]*999999)|list', '("x"*200000).split("x")',
        '(["a"]*50000)|join("x"*100)', '(["x"*100]*30000)|join', '("x"*1000000).replace("", "xx")',
    ):
        yield "{{ " + expr + " }}", {}, "blocked" if expr.startswith("raise_exception") else "."
    yield "{% for x in items %}{% for y in items %}{{x}}{% endfor %}{% endfor %}", dict(max_steps=120), "fuel"
    yield "{% for i in items %}a{% endfor %}", dict(max_loop_iters=2), "iterations"
    yield "{% for i in items %}aaaa{% endfor %}", dict(max_output_chars=40), "output"
    yield ("{% set n=namespace(s='x') %}{% for i in items %}{% set n.s=n.s+n.s %}{% endfor %}",
           dict(max_output_chars=128), "size")
    yield "{% if true %}"*90 + "x" + "{% endif %}"*90, {}, "depth"
    yield "{{" + "("*90 + "1" + ")"*90 + "}}", {}, "depth"
    yield "{% set n=namespace() %}{% set n.x=n %}", {}, "cycle"
    yield "{% set a=namespace() %}{% set b=namespace(x=a) %}{% set a.y=[b] %}", {}, "cycle"
    yield "{% import 'x' %}", {}, "unsupported"
    for family in ("gemma2", "gemma3_text", "mistral"):
        yield FIXTURES[family]["chat_template"], {}, "alternate"
    yield ("{% set ns=namespace(x='') %}{% for i in many %}{% set ns.x=ns.x+s %}{% endfor %}",
           dict(many=[0]*10000, s="a"*100), "allocation")
    for expr in ("'z' in s", "'z' not in s", "s==s", "s!=s"):
        yield "{% for i in items %}{% set a=" + expr + " %}{% endfor %}", dict(s="a"*700000, max_steps=8000), "fuel"
    for op in ("selectattr('v')", "rejectattr('v')", "map(attribute='v')", "select", "reject"):
        yield ("{% for i in items %}{% set a=rows|" + op + " %}{% endfor %}",
               dict(rows=[{"v": 1}]*1000, max_steps=8000), "fuel")
    cycle = []
    cycle.append(cycle)
    for value in (cycle, jm.Namespace(), b"x", object(), dict, set(), (), float("nan"), float("inf"),
                  {"__bad": 1}):
        yield "{{ bad|tojson }}", {"bad": value}, "."


@pytest.mark.parametrize("source,options,reason", list(attacks()))
def test_rejections(source, options, reason):
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        start = perf_counter()
        with pytest.raises(TemplateError, match=reason):
            render(source, items=list(range(24)), messages=[dict(role="assistant", content="a")],
                   d={}, big=2**255, **options)
        assert perf_counter() - start < 1
        if not tracing:
            assert tracemalloc.get_traced_memory()[1] < 8 * 1024**2
    finally:
        if not tracing:
            tracemalloc.stop()


def test_source_constraints():
    lines = Path(jm.__file__).read_text().splitlines()
    assert sum(bool(line.strip()) and not line.lstrip().startswith("#") for line in lines) <= 450
    assert "getattr" not in "\n".join(lines)
    forbidden = {"torch", "mlx", "transformers", "jinja2", "sentencepiece", "protobuf", "numpy"}
    for module in (jm, sp, tokenizer):
        for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
            if isinstance(node, ast.Import):
                assert all(forbidden.isdisjoint(alias.name.split(".")) for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                assert forbidden.isdisjoint((node.module or "").split("."))


def varint(n):
    n &= (1 << 64) - 1
    out = bytearray()
    while n >= 128:
        out.append(128 | (n & 127))
        n >>= 7
    return bytes(out) + bytes([n])


def field(n, v, wire=0):
    if wire == 0:
        v = varint(v)
    if wire == 2:
        v = varint(len(v)) + v
    return varint(n*8 + wire) + v


BASE = [("<unk>", 0., 2), ("<s>", 0., 3), ("</s>", 0., 3), ("<tag>", 0., 4)]
NORMAL = [(p, -12., 1) for p in "▁heloabc"]
NORMAL += [(p, -float(i), 1) for p, i in zip(("he", "hel", "hell", "hello", "▁hello", "bc", "ab"),
                                              (1, 2, 3, 4, 5, 7, 8))]
BYTES = [(f"<0x{i:02X}>", 0., 6) for i in range(256)]
PIECES = BASE + NORMAL + BYTES
CORPUS = ["hello", "hello hello", "hello🙂漢字", "abc", "hello <tag> hello", "🙂漢字", "a  b\nc", ""]
EXTRAS = field(80, 77) + field(81, b"12345678", 1) + field(82, b"unknown", 2) + field(83, b"abcd", 5)


def binary(kind, pieces=PIECES, extras=EXTRAS, *, fallback=True, normalizer=None, trainer=b""):
    out = bytearray(extras)
    for text, score, ty in pieces:
        record = field(1, text.encode(), 2) + extras + field(2, struct.pack("<f", score), 5) + field(3, ty)
        out.extend(field(1, record, 2))
    spec = (field(3, kind) + field(35, fallback) + field(40, 0) + field(41, 1) + field(42, 2)
            + extras + field(43, -1) + trainer)
    if normalizer is None:
        normalizer = field(3, 1) + field(4, 0) + extras + field(5, 1)
    return bytes(out) + field(2, spec, 2) + field(3, normalizer, 2)


@pytest.mark.parametrize("kind", [1, 2])
def test_model_roundtrip(kind):
    raw = binary(kind)
    model = sp.parse_model(raw)
    assert model == sp.parse_model(binary(kind, extras=b""))
    assert len(varint(-1)) == 10 and model.trainer["pad_id"] == -1
    tok = Tokenizer(*sp.read_model(raw))
    assert tok.bos_token_id == 1 and tok.eos_token_ids == (2,) and tok.pad_token_id is None
    assert tok.encode("<tag>") == [3] and tok.decode([1, 3, 2]) == "<tag>"
    for text in CORPUS:
        assert tok.decode(tok.encode(text)).encode() == text.encode()
    assert tok.encode("🙂漢字") == [4] + [19 + b for b in "🙂漢字".encode()]
    assert tok.encode("hello") == [16]
    assert tok.encode("abc") == [4, 9, 17]
    model.pieces[18] = ("ab", -6., 1)
    assert Tokenizer(*sp.convert(model)).encode("abc") == [4, 18, 11]


def test_bpe_leftmost_ties_and_stale_heap_entries():
    model = sp.parse_model(binary(2))
    model.pieces[17:19] = [("bc", -5., 1), ("ab", -5., 1)]
    tok = Tokenizer(*sp.convert(model))
    assert not tok._ranks and len(tok._sp_scores) == len(NORMAL)
    assert tok.encode("abc") == [4, 18, 11]
    assert tok._merge_sp_scores("abcabc") == ["ab", "c", "ab", "c"]
    model.pieces += [("ca", -4., 1), ("cab", -6., 1)]
    assert Tokenizer(*sp.convert(model))._merge_sp_scores("cabc") == ["ca", "bc"]


@pytest.mark.parametrize("kind", [1, 2])
def test_preserve_unused_slots(kind):
    pieces = PIECES[:4] + [("hole", 50., 5), ("<0x41>", 0., 5), ("a", 0., 5)] + PIECES[4:]
    tok = Tokenizer(*sp.read_model(binary(kind, pieces)))
    assert tok.vocab_size == len(pieces)
    assert tok._tokens == {i: w for i, (w, _, _) in enumerate(pieces)}
    assert tok.decode([4, 5, 6]) == "hole<0x41>a"
    assert tok.encode("hello") == [19]
    assert tok.encode("abc") == [7, 12, 20]
    assert tok._fallback[65] == 22 + 65
    assert "hole" not in tok.vocab and "hole" not in tok._added
    assert "hole" not in (tok._sp_scores if kind == 2 else tok._scores)
    assert {4, 5, 6}.isdisjoint(tok.encode("holea<0x41>") + list(tok.vocab.values()))


@pytest.mark.parametrize("vocab", [[["a", -1], ["b", -1]], [[0, "a", -1], [2, "b", -1]],
                                   [[0, "a", -1], [1, "hole", 99], [2, "b", -1]]])
def test_unigram_sparse_vocab(vocab):
    tok = Tokenizer(dict(model=dict(type="Unigram", vocab=vocab, unused_tokens=[(1, "hole")])),
                    dict(sp_normalizer=dict(add_dummy_prefix=False)))
    assert tok.encode("ab") == [0, 2] and tok.decode([1]) == "hole"


@pytest.mark.parametrize("kind", [1, 2])
def test_normal_markers_are_not_control_tokens(kind):
    pieces = BASE + NORMAL + [("<pad>", -1., 1), ("<bos>", -1., 1)] + BYTES
    tok = Tokenizer(*sp.read_model(binary(kind, pieces)))
    assert tok.pad_token_id is None
    assert "<bos>" not in tok._added and tok.decode([20]) == "<bos>"


@pytest.mark.parametrize("bad", [
    b"", b"\x80", b"\0", b"\xff"*10, b"\x80"*9+b"\x02", b"\x0a\x10x", b"\x0d12",
    b"\x0b", b"\x0c", b"\x0e", b"\x0f", field(2**29, 1), binary(1)[:-1],
    binary(1, BASE + [("", 1., 1)]), binary(1, BASE + [("x", 0., 7)]),
    binary(1, BASE + [("x", float("inf"), 1)]), binary(1, BASE + [("x", float("nan"), 1)]),
    binary(1, BASE + BASE), binary(3), binary(1, trainer=field(42, 275)),
    binary(1, trainer=field(43, -2)), binary(2, PIECES[:-1]),
    binary(2, PIECES[:-1] + [("<0xFF>", 0., 5)]),
], ids=[f"bad-{n}" for n in range(23)])
def test_bad_wire_or_model(bad):
    with pytest.raises(ValueError):
        sp.read_model(bad)


def charsmap():
    # Root base 1. Each edge XORs the parent's base with the next UTF-8 byte.
    units = [0]*256
    units[0] = 1 << 10

    def edge(parent, label, base, offset=None):
        index = parent ^ label
        units[index] = ((index ^ base) << 10) | label
        if offset is not None:
            units[index] |= 256
            units[base] = 0x80000000 | offset

    edge(1, 0xEF, 2)
    edge(2, 0xAC, 3)
    edge(3, 0x81, 4, 0)  # ﬁ
    edge(1, 13, 5, 3)
    edge(5, 10, 6, 5)
    edge(1, 9, 7, 7)
    return struct.pack("<257I", 1024, *units) + b"fi\0R\0\n\0 \0"


def test_darts_longest_prefix_and_bad_tables():
    blob = charsmap()
    assert sp.PrecompiledCharsMap(b"").normalize("ﬁ") == "ﬁ"
    assert sp.PrecompiledCharsMap(blob)("éﬁ\r\n\r🙂\0ﬁ") == "éfi\nR🙂\0fi"
    for bad in (b"x", bytes(4), struct.pack("<I", 3) + b"abc", blob[:100], blob[:-1],
                blob[:-2] + b"\xff\0", blob[:20] + bytes(4) + blob[24:],
                blob[:20] + struct.pack("<I", 0x800000FF) + blob[24:],
                struct.pack("<II", 4, 9 << 10)):
        with pytest.raises(ValueError):
            sp.read_model(binary(2, normalizer=field(2, bad, 2)))
    with pytest.raises(ValueError, match="bounds"):
        sp.PrecompiledCharsMap(struct.pack("<II", 4, 0))("x")


@pytest.mark.parametrize("kind", [1, 2])
def test_normalization_and_priority(kind):
    specials = [(" ﬁ ", 0., 4), (" ﬁﬁ ", 0., 3)]
    pieces = BASE + NORMAL + specials + [(c, -12., 1) for c in "wrdfi\n"] + BYTES
    norm = field(2, charsmap(), 2)
    tok = Tokenizer(*sp.read_model(binary(kind, pieces, normalizer=norm)))
    words = lambda text: "".join(tok._tokens[i] for i in tok.encode(text))
    assert words("   hello   world  ") == "▁hello▁world"
    assert words(" \t\tﬁ\r\n  ") == "▁fi\n"
    assert tok.encode("   ") == tok.encode("\t") == []
    assert tok.encode(" ﬁ  ﬁﬁ ") == [19, 20]
    assert tok.decode([19, 20]) == " ﬁ "
    assert tok.encode("hello!") == [16, tok.vocab["<0x21>"]]
    no_bytes = binary(kind, pieces[:-256], fallback=False, normalizer=norm)
    assert Tokenizer(*sp.read_model(no_bytes)).encode("hello!") == [16, 0]
    plain = binary(kind, BASE + [(" ", 0., 1), ("x", 0., 1)], fallback=False,
                   normalizer=field(3, 0) + field(5, 0))
    assert Tokenizer(*sp.read_model(plain)).encode("x  x") == [5, 4, 5]


def test_large_score_vocab():
    pieces = PIECES + [(f"padding_{i:08d}_suffix", -10., 1) for i in range(50000)]
    raw = binary(2, pieces, extras=b"")
    start = perf_counter()
    data, options = sp.read_model(raw)
    assert not data["model"].get("merges")
    tok = Tokenizer(data, options)
    assert tok.vocab_size == len(pieces)
    assert tok.encode("abc"*10000) == [4] + [9, 17]*10000
    assert perf_counter() - start < 5


def test_model_directory(tmp_path):
    with pytest.raises(FileNotFoundError) as exc:
        load_tokenizer(tmp_path)
    for name in ("config.json", "tokenizer.json", "safetensors", "tokenizer_config.json", "--backend echo"):
        assert name in str(exc.value)
    model = tmp_path / "tokenizer.model"
    model.write_bytes(binary(2, normalizer=b""))
    config = dict(chat_template="{{bos_token}}{{pad_token}}{{messages[0].content}}{{unk_token}}{{eos_token}}",
                  pad_token={"content": "[PAD]"})
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    (tmp_path / "config.json").write_text('{"eos_token_id": 2}')
    tok = load_tokenizer(tmp_path)
    assert tok.encode("  hello  ") == [16]
    message = [dict(role="user", content="hi")]
    assert tok.apply_chat_template(message) == "<s>[PAD]hi<unk></s>"
    assert tok.apply_chat_template(message, bos_token="A", eos_token="B") == "A[PAD]hi<unk>B"
    model.write_bytes(b"\x80")
    with pytest.raises(ValueError, match="Malformed tokenizer"):
        load_tokenizer(tmp_path)
    (tmp_path / "config.json").unlink()
    (tmp_path / "tokenizer.json").write_text('{"model":{"type":"BPE","vocab":{"x":0}}}')
    assert load_tokenizer(tmp_path).encode("x", False) == [0]


def test_review_regressions():
    # P1.1: whitespace normalization across protected tokens & genuine leading spaces.
    for kind in (1, 2):
        tok_preserve = Tokenizer(*sp.read_model(binary(kind, normalizer=field(3, 1) + field(4, 0) + field(5, 1))))
        for text in (" hello", "a<tag>b", "<tag>hello", "hello <tag> hello", "a <tag> b"):
            assert tok_preserve.decode(tok_preserve.encode(text)) == text
        tok_collapse = Tokenizer(*sp.read_model(binary(kind, normalizer=b"")))
        for text in ("a <tag> b", "a<tag>b", "<tag>hello"):
            assert tok_collapse.decode(tok_collapse.encode(text)) == text
        assert tok_collapse.decode(tok_collapse.encode("  a  <tag>  b  ")) == "a <tag> b"
        assert tok_collapse.encode("   ") == []

    # P1.2: UNUSED intermediate merge builds NORMAL final token, never emits UNUSED id.
    unused_pieces = [("<unk>", 0., 2), ("<s>", 0., 3), ("</s>", 0., 3),
                     ("a", -10., 1), ("b", -10., 1), ("c", -10., 1),
                     ("ab", -1., 5), ("abc", -2., 1)]
    raw_u = binary(2, unused_pieces, fallback=False, normalizer=field(3, 0) + field(4, 0) + field(5, 1), extras=b"")
    tok_u = Tokenizer(*sp.read_model(raw_u))
    assert tok_u.encode("abc") == [7]
    assert tok_u.encode("ab") == [3, 4]
    assert 6 not in tok_u.encode("abc") and 6 not in tok_u.encode("ab")

    # P1.3: special token overrides validate and stay consistent across encode & render.
    raw_nofb = binary(2, PIECES[:20], fallback=False, extras=b"")
    d, o = sp.read_model(raw_nofb)
    o["unk_token_id"] = 19
    o.pop("unk_token", None)
    tok_ov = Tokenizer(d, o)
    assert tok_ov.encode("?")[-1] == 19
    assert tok_ov._chat_tokens["unk_token"] == tok_ov._tokens[19]
    for bad in ({"bos_token_id": 999}, {"eos_token_id": 999}, {"bos_token": "<s>", "bos_token_id": 2}):
        d2, o2 = sp.read_model(raw_nofb)
        o2.pop("bos_token", None)
        with pytest.raises(ValueError):
            Tokenizer(d2, o2 | bad)

    # P2.4: consecutive unknown chars coalesce when byte fallback is disabled.
    for kind in (1, 2):
        tok_nk = Tokenizer(*sp.read_model(binary(kind, PIECES[:20], fallback=False, extras=b"")))
        assert tok_nk.encode("??") == [4, 0]

    # P2.5: Namespace is not a dict/mapping.
    assert render("{{ n is mapping }}", n=None) == "False"
    assert render("{% set n = namespace(x=1) %}{{ n is mapping }}") == "False"
    for bad in ("{% set n=namespace(x=1) %}{{ n|tojson }}",
                "{% set n=namespace(x=1) %}{{ n|length }}"):
        with pytest.raises(TemplateError):
            render(bad)
    assert render("{% set n=namespace(x=1) %}{{ n == {'x': 1} }}") == "False"

    # P2.6: single-underscore JSON keys work whether present or missing; dunder blocked.
    assert render("{{ d.get('_missing', 'fallback') }}:{{ d.get('_id') }}:{{ d['_id'] }}", d={"_id": 3}) == "fallback:3:3"
    assert render("{{ d.get('_missing', 'fallback') }}", d={}) == "fallback"

    # P2.7: chained comparisons, missing|items, map('tojson', indent).
    assert render("{{ 3 < 2 < 1 }},{{ 1 < 2 < 3 }},{{ 1 < 2 < 1 }}") == "False,True,False"
    assert render("{{ missing|items|list|length }}") == "0"
    assert render("{{ rows|map('tojson', 2)|join('\\n') }}", rows=[{"a": 1}]) == '{\n  "a": 1\n}'
    assert render("{{ rows|map('tojson', indent=2)|join('\\n') }}", rows=[{"a": 1}]) == '{\n  "a": 1\n}'
