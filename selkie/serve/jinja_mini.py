"""Bounded Jinja subset for text chat. Only plain JSON data may enter the renderer."""
from datetime import datetime
import json
import math
import operator as op
import re

class Namespace:
    __slots__ = ('data',)
    def __init__(self, data=()): self.data = dict(data)
class TemplateError(ValueError): pass
class UnsupportedChatTemplateError(TemplateError): pass
class Missing:
    def __bool__(self): return False
    def __str__(self): return ''
    def __contains__(self, item): return False

UNDEF = Missing()
TOKEN = re.compile(r"""\s+|[A-Za-z_]\w*|\d+(?:\.\d+)?|'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|==|!=|<=|>=|.""", re.S)
ESC = re.compile(r'\\([\\\'"nrt]|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4})')
OPEN = re.compile(r'{[{%#]-?')
OPS = {'+': op.add, '-': op.sub, '*': op.mul, '%': op.mod, '==': op.eq, '!=': op.ne,
       '<': op.lt, '>': op.gt, '<=': op.le, '>=': op.ge, 'in': lambda x, y: x in y,
       'not in': lambda x, y: x not in y}
CMP = {'==', '!=', '<', '>', '<=', '>=', 'in', 'not'}
PREC = {v: i for i, group in enumerate([['or'], ['and'], list(CMP), ['+', '-'],
                                       ['~'], ['*', '%'], ['is']], 1) for v in group}
METHODS = {str: {k: vars(str)[k] for k in 'strip lstrip rstrip startswith endswith split lower upper replace'.split()},
           dict: {'get': dict.get, 'keys': dict.keys, 'values': dict.values, 'items': dict.items}}
LITERALS = {'true': True, 'false': False, 'none': None, 'True': True, 'False': False, 'None': None}

def require(ok, reason='syntax'):
    if not ok: raise TemplateError(reason)

def data_key(key):
    require(type(key) is str and not key.startswith('__'), 'private or invalid key')
    return key

def public(key):
    require(type(key) is str and key.isidentifier() and not key.startswith('_'), 'private or invalid name')
    return key

def tags(src):
    pos = count = 0
    while match := OPEN.search(src, pos):
        text = src[pos:match.start()]
        yield 'text', text.rstrip() if match[0].endswith('-') else text
        kind, pos = match[0][1], match.end()
        end = ('}' if kind == '{' else kind) + '}'
        if kind == '#':
            j = src.find(end, pos); require(j >= 0); trim, pos = src[j - 1] == '-', j + 2
        else:
            tokens, level = [], 0
            while True:
                trim = src.startswith('-' + end, pos)
                if not level and (trim or src.startswith(end, pos)): pos += 2 + trim; break
                token = TOKEN.match(src, pos, pos + 100001); require(token is not None, 'unterminated tag')
                pos, s = token.end(), token[0]
                if s.isspace(): continue
                require(s not in ("'", '"')); level += (s in '([{') - (s in ')]}'); count += 1
                require(level >= 0 and count <= 30000 and len(s) <= 100000, 'source'); tokens.append(s)
            require(tokens)
            if kind == '%' and tokens[0] in ('end', 'text', 'out'): raise UnsupportedChatTemplateError('tag')
            yield ('out' if kind == '{' else tokens.pop(0)), tokens
        if trim:
            while pos < len(src) and src[pos].isspace(): pos += 1
    yield 'text', src[pos:]; yield 'end', []

class Parser:
    # Tags stream in source order. Expressions consume the current tag's reversed
    # token stack using precedence climbing and build data-only instruction tuples.
    def __init__(self, src, depth):
        self.tags, self.limit = iter(tags(src)), depth

    def take(self, expected=None):
        require(self.ts and (expected is None or self.ts[-1] == expected))
        return self.ts.pop()

    def eat(self, s):
        if self.ts and self.ts[-1] == s: self.ts.pop(); return True
        return False

    def args(self, end, d):
        args = []
        if not self.eat(end):
            while True:
                name = (public(self.take()), self.take())[0] if len(self.ts) > 1 and self.ts[-2] == '=' else None
                args.append((name, self.expr(d + 1)))
                if self.eat(end): break
                self.take(',')
                if self.eat(end): break
        return args

    def expr(self, d=0, p=0):
        require(d <= self.limit, 'depth'); s = self.take()
        if s == '(': x = self.expr(d + 1); self.take(')')
        elif s == '[': x = ('list', self.args(']', d))
        elif s == '{':
            pairs = []
            while not self.eat('}'):
                key = self.expr(d + 1); self.take(':'); pairs.append((key, self.expr(d + 1)))
                if not self.eat(','): self.take('}'); break
            x = ('dict', pairs)
        elif s in ('not', '-'): x = ('unary', s, self.expr(d + 1, 3 if s == 'not' else 8))
        elif s[0] in ("'", '"'): x = ('lit', ESC.sub(lambda m:m[0].encode().decode('unicode_escape'), s[1:-1]))
        elif s[0].isdigit(): x = ('lit', float(s) if '.' in s else int(s))
        elif s in LITERALS: x = ('lit', LITERALS[s])
        else:
            require(s.isidentifier())
            x = ('call', public(s), self.args(')', d)) if self.eat('(') else ('var', public(s))
        while self.ts:
            tok = self.ts[-1]
            if self.eat('['):
                parts = [self.expr(d + 1) if self.ts[-1] != ':' else ('lit', None)]
                while self.eat(':'):
                    require(len(parts) < 3)
                    parts.append(('lit', None) if self.ts[-1] in (':', ']') else self.expr(d + 1))
                self.take(']'); x = ('index', x, parts)
            elif self.eat('.'):
                key = public(self.take())
                x = ('method', x, key, self.args(')', d)) if self.eat('(') else ('index', x, [('lit', key)])
            elif self.eat('|'): x = ('filter', x, public(self.take()), self.args(')', d) if self.eat('(') else [])
            elif tok == 'if' and p == 0:
                self.take(); test = self.expr(d + 1, 1)
                x = ('cond', test, x, self.expr(d + 1) if self.eat('else') else ('lit', UNDEF))
            elif tok in PREC and PREC[tok] >= p:
                self.take()
                if tok == 'is':
                    neg, name = self.eat('not'), public(self.take())
                    args = self.args(')', d) if self.eat('(') else ([(None, self.expr(d + 1, 8))] if name == 'equalto' else [])
                    x = ('test', x, neg, name, args)
                elif tok in CMP:
                    if tok == 'not': self.take('in')
                    chain = [('not in' if tok == 'not' else tok, self.expr(d + 1, PREC[tok] + 1))]
                    while self.ts and self.ts[-1] in CMP:
                        c = self.take()
                        if c == 'not': self.take('in')
                        chain.append(('not in' if c == 'not' else c, self.expr(d + 1, PREC[c] + 1)))
                    x = ('cmp', x, chain)
                else: x = ('op', tok, x, self.expr(d + 1, PREC[tok] + 1))
            else: break
        return x

    def block(self, d=0):
        require(d <= self.limit, 'depth'); body = []
        for tag, tokens in self.tags:
            if tag == 'text':
                if tokens: body.append(('text', tokens))
                continue
            self.ts = tokens[::-1]
            if tag in ('else', 'elif', 'endif', 'endfor', 'endgeneration', 'endmacro', 'end'):
                require(tag == 'elif' or not tokens); return body, tag
            if tag == 'out': body.append(('out', self.expr()))
            elif tag == 'set':
                name = public(self.take()); field = public(self.take()) if self.eat('.') else None
                self.take('='); body.append(('set', name, field, self.expr()))
            elif tag == 'if':
                branches = []
                while tag in ('if', 'elif', 'else'):
                    test = ('lit', True) if tag == 'else' else self.expr(); require(not self.ts)
                    nodes, tag = self.block(d + 1); branches.append((test, nodes))
                require(tag == 'endif'); body.append(('if', branches))
            elif tag == 'for':
                names = [public(self.take())]
                while self.eat(','): names.append(public(self.take()))
                self.take('in'); seq = self.expr(0, 1); test = self.expr() if self.eat('if') else ('lit', True)
                require(not self.ts); nodes, tag = self.block(d + 1); require(tag == 'endfor')
                body.append(('for', names, seq, test, nodes))
            elif tag == 'macro':
                name = public(self.take()); self.take('('); params = []
                if not self.eat(')'):
                    while True:
                        params.append((public(self.take()), self.expr(d + 1) if self.eat('=') else None))
                        if self.eat(')'): break
                        self.take(',')
                        if self.eat(')'): break
                require(not self.ts); nodes, tag = self.block(d + 1); require(tag == 'endmacro')
                body.append(('macro', name, params, nodes))
            elif tag == 'generation':
                require(not self.ts); nodes, tag = self.block(d + 1); require(tag == 'endgeneration'); body.extend(nodes)
            else: raise UnsupportedChatTemplateError('unsupported tag ' + tag)
            require(not self.ts)
        raise TemplateError('unterminated block')

class Renderer:
    def __init__(self, steps, iters, size, alloc, depth, context):
        self.steps, self.iters, self.size, self.alloc, self.depth = steps, iters, size, alloc, depth
        self.frames, self.out, self.used = [context], [], 0
        self.macros, self.active_macros = {}, set()
        for key in context: public(key)
        self.scan(context, external=True)

    def tick(self, n=1):
        self.steps -= max(1, n)
        require(self.steps >= 0, 'fuel')
    def charge(self, n):
        self.alloc -= n
        require(self.alloc >= 0, 'allocation limit')
    def reserve(self, n, kind, wide=False):
        require(n <= self.size, 'size')
        self.charge(n * (4 if wide else 1) if kind is str else 64 + n * (32 if kind in (dict, Namespace) else 8))

    def made(self, x):
        t = type(x)
        if t is Namespace: self.reserve(len(x.data), Namespace)
        elif t in (str, list, tuple, dict): self.reserve(len(x), t, t is str and not x.isascii())
        elif t is int: require(x.bit_length() <= 256, 'integer')
        elif t is float: require(math.isfinite(x), 'non-finite number')
        return x

    # Walk every referenced item before recursive comparisons or serialization.
    # For namespace writes only the incoming edge can introduce a cycle.
    def scan(self, x, d=0, external=False, target=None):
        self.tick()
        require(d <= self.depth and (target is None or x is not target), 'depth' if d > self.depth else 'cycle')
        t = type(x)
        if t is str:
            require(len(x) <= self.size, 'size')
            return self.tick(len(x)//256)
        if t is Namespace and not external:
            require(len(x.data) <= self.size, 'size')
            for k, v in x.data.items():
                self.tick(len(public(k))//256)
                self.scan(v, d + 1, external, target)
        elif t is dict or t is list or (not external and t is tuple):
            require(len(x) <= self.size, 'size')
            for k in x:
                if t is dict:
                    self.tick(len(data_key(k))//256)
                    self.scan(x[k], d + 1, external, target)
                else: self.scan(k, d + 1, external, target)
        else:
            require(t is int or t is float or t is bool or x is None or (not external and x is UNDEF), 'unsafe value')
            self.made(x)
    def lookup(self, key): return next((f[key] for f in reversed(self.frames) if key in f), UNDEF)

    def index(self, x, key):
        if type(x) is Namespace: return x.data.get(public(key), UNDEF)
        if type(x) is dict: return x.get(data_key(key), UNDEF)
        if type(key) is str: data_key(key); return UNDEF
        require(type(x) in (str, list, tuple) and type(key) in (int, slice), 'index')
        if type(key) is slice: self.reserve(len(range(*key.indices(len(x)))), type(x), type(x) is str and not x.isascii())
        elif not -len(x) <= key < len(x): return UNDEF
        elif type(x) is str: self.charge(4)
        return x[key]

    def binary(self, s, x, y):
        if s == '~':
            sx, sy = self.string(x), self.string(y)
            self.reserve(len(sx) + len(sy), str, not (sx.isascii() and sy.isascii()))
            return sx + sy
        if s in ('==', '!=', '<', '>', '<=', '>=', 'in', 'not in'):
            if s.endswith('in') and isinstance(y, dict): data_key(x)
            self.scan(x)
            self.scan(y)
            return OPS[s](x, y)
        if s in ('+', '*') and (type(x) in (str, list, tuple) or type(y) in (str, list, tuple)):
            if s == '+':
                require(type(x) is type(y))
                self.reserve(len(x) + len(y), type(x), type(x) is str and not (x.isascii() and y.isascii()))
            else:
                seq, n = (x, y) if type(y) is int else (y, x)
                require(type(n) is int and abs(n) <= self.size, 'size')
                self.reserve(len(seq)*max(0, n), type(seq), type(seq) is str and not seq.isascii())
            return OPS[s](x, y)
        require(type(x) in (int, float) and type(y) in (int, float) and (s != '%' or y != 0), 'arithmetic')
        return self.made(OPS[s](x, y))

    def test(self, x, name=None, *args):
        if name is None: return bool(x)
        if name == 'equalto': return self.binary('==', x, *args)
        t = type(x)
        tests = {'defined': x is not UNDEF, 'undefined': x is UNDEF, 'none': x is None, 'string': t is str,
                 'false': x is False, 'true': x is True, 'mapping': t is dict, 'integer': t is int,
                 'number': t in (int, float), 'iterable': t in (list, tuple, str, dict), 'sequence': t in (list, tuple, str)}
        if name not in tests: raise UnsupportedChatTemplateError('test')
        return tests[name]

    def method(self, x, key, v):
        try: fn = METHODS[type(x)][key]
        except KeyError: raise UnsupportedChatTemplateError('method') from None
        if key == 'get': data_key(v[0]); return fn(x, *v)
        self.tick(len(x) if type(x) is dict else len(x)//256)
        if type(x) is dict:
            self.reserve(len(x), list)
            if key == 'items': self.charge(80*len(x))
            return list(fn(x, *v))
        if key == 'replace':
            old, new = v[:2]
            count = v[2] if len(v) > 2 else -1
            require(type(old) is type(new) is str and type(count) is int)
            hits = x.count(old)
            if count >= 0: hits = min(hits, count)
            self.reserve(len(x) + hits*(len(new) - len(old)), str, not (x.isascii() and new.isascii()))
            return fn(x, *v)
        if key == 'split':
            limit = min(self.steps, self.alloc//64, self.size)
            result = fn(x, v[0] if v else None, v[1] if len(v) == 2 and 0 <= v[1] < limit else limit)
            require(len(result) <= limit and len(v) <= 2, 'split limit')
            self.tick(len(result))
            return self.made([self.made(part) for part in result])
        if key.endswith('strip') and v and v[0]: self.tick(len(v[0])*len(x)//256)
        return self.made(fn(x, *v))

    def string(self, x):
        require(type(x) in (str, int, bool, float, type(None), Missing), 'scalar required')
        return self.made(str(x))

    def filter(self, x, key, v, kw):
        options = ('indent',) if key == 'tojson' else ('attribute', 'indent') if key == 'map' else ('attribute',) if key == 'join' else ()
        if any(k not in options for k in kw): raise UnsupportedChatTemplateError('filter option')
        if key in ('items', 'keys', 'values') and x is UNDEF: return []
        if key in ('items', 'keys', 'values', 'lower', 'upper', 'trim'):
            return self.method(x, 'strip' if key == 'trim' else key, v)
        if key == 'default': return (v or [''])[0] if x is UNDEF or (v[1:] and v[1] and not x) else x
        if key == 'length': return len(x)
        if key in ('first', 'last'): return self.index(x, 0 if key == 'first' else -1)
        if key == 'string': return self.string(x)
        if key == 'safe': require(not v and not kw); return x
        if key == 'capitalize': return self.made(str.capitalize(x))
        if key == 'tojson':
            require(len(v) <= 1 and not (v and 'indent' in kw), 'indent'); self.scan(x)
            indent = v[0] if v else kw.get('indent')
            require(indent is None or type(indent) is int and 0 <= indent <= 256, 'indent')
            return self.join(json.JSONEncoder(ensure_ascii=False, allow_nan=False, indent=indent).iterencode(x), '')
        if key not in ('join', 'map', 'list', 'reverse', 'select', 'reject', 'selectattr', 'rejectattr'):
            raise UnsupportedChatTemplateError('filter')
        require(self.test(x, 'iterable'))
        self.tick(len(x) * max(1, len(v)))
        attr = v.pop(0) if key.endswith('attr') else kw.get('attribute')
        if attr is not None:
            public(attr)
            self.tick(len(x)*len(attr)//256)
        def field(u): return self.index(u, attr) if attr is not None else u
        if key == 'join': return self.join((field(u) for u in x), v[0] if v else '')
        if key == 'reverse' and type(x) is str: return self.made(x[::-1])
        self.reserve(len(x), list)
        if key == 'reverse': return list(reversed(x))
        if key == 'list': return list(x)
        if key == 'map':
            if attr is not None: return [field(u) for u in x]
            name = public(v[0])
            return [self.filter(u, name, v[1:], {k: w for k, w in kw.items() if k != 'attribute'}) for u in x]
        return [u for u in x if self.test(field(u), *v) != key.startswith('reject')]

    def join(self, values, sep):
        require(type(sep) is str)
        self.charge(64)
        parts, length = [], 0
        for u in values:
            s = self.string(u)
            self.tick((len(s) + len(sep))//256)
            length += len(s) + (len(sep) if parts else 0)
            require(length <= self.size, 'size')
            self.charge(8)
            parts.append(s)
        self.reserve(length, str, not sep.isascii() or any(not s.isascii() for s in parts))
        return sep.join(parts)

    def call_macro(self, name, a, d):
        require(name not in self.active_macros, 'recursion')
        params, nodes = self.macros[name]
        pos, kw = [], {}
        for k, v in a:
            if k is None: require(not kw, 'arguments'); pos.append(self.value(v, d + 1))
            else: require(k not in kw, 'arguments'); kw[k] = self.value(v, d + 1)
        require(len(pos) <= len(params) and all(k in {p for p, _ in params} for k in kw), 'arguments')
        frame = {}
        for (p, _), val in zip(params, pos): require(p not in kw, 'arguments'); frame[p] = val
        for p, default in params[len(pos):]:
            frame[p] = kw[p] if p in kw else (self.value(default, d + 1) if default is not None else UNDEF)
        self.active_macros.add(name); saved, self.out = self.out, []; self.frames.append(frame)
        try: self.walk(nodes); return self.made(''.join(self.out))
        finally: self.frames.pop(); self.out = saved; self.active_macros.remove(name)

    def value(self, node, d=0):
        require(d <= self.depth, 'depth')
        self.tick()
        def ev(a): return self.value(a, d + 1)
        def args(a):
            require(all(k is None for k, _ in a))
            return [ev(v) for _, v in a]
        match node:
            case 'lit', x: return self.made(x)
            case 'var', key: return self.lookup(key)
            case 'list', a: return self.made(args(a))
            case 'dict', a: return self.made({data_key(ev(k)): ev(v) for k, v in a})
            case 'cond', test, a, b: return ev(a) if ev(test) else ev(b)
            case 'unary', s, a: return (not ev(a)) if s == 'not' else self.binary('-', 0, ev(a))
            case 'call', 'namespace', a: return self.made(Namespace((public(k), ev(v)) for k, v in a))
            case 'call', 'raise_exception', a:
                vals = args(a); require(len(vals) == 1 and type(vals[0]) is str); raise TemplateError(vals[0])
            case 'call', 'strftime_now', a:
                vals = args(a); require(len(vals) == 1 and type(vals[0]) is str and len(vals[0]) <= 64, 'strftime format')
                try: return self.made(datetime.now().strftime(vals[0]))
                except ValueError as e: raise TemplateError('strftime format') from e
            case 'call', name, a if name in self.macros: return self.call_macro(name, a, d)
            case 'index', a, b:
                x, parts = ev(a), [ev(v) for v in b]
                if len(parts) == 1: return self.index(x, parts[0])
                require(all(v is None or type(v) is int for v in parts) and parts[2:] != [0], 'slice')
                return self.index(x, slice(*parts))
            case 'test', a, neg, name, b: return neg != self.test(ev(a), name, *args(b))
            case 'cmp', a, chain:
                left = ev(a)
                for s, b in chain:
                    right = ev(b)
                    if not self.binary(s, left, right): return False
                    left = right
                return True
            case 'op', s, a, b:
                x = ev(a)
                if s == 'and': return x and ev(b)
                if s == 'or': return x or ev(b)
                return self.binary(s, x, ev(b))
            case 'method', a, key, b: return self.method(ev(a), key, args(b))
            case 'filter', a, key, b:
                kw = {k:ev(v) for k, v in b if k}
                return self.filter(ev(a), key, [ev(v) for k, v in b if not k], kw)
        raise UnsupportedChatTemplateError('function')

    def walk(self, body):
        for node in body:
            self.tick()
            match node:
                case ('text'|'out'), a:
                    s = a if node[0] == 'text' else self.string(self.value(a))
                    self.used += len(s)
                    require(self.used <= self.size, 'output')
                    self.made(s)
                    self.charge(8)
                    self.out.append(s)
                case 'set', name, key, a:
                    x = self.value(a)
                    self.charge(32)
                    if key:
                        ns = self.lookup(name)
                        require(type(ns) is Namespace)
                        self.scan(x, target=ns)
                        ns.data[key] = x
                    else: self.frames[-1][name] = x
                case 'if', branches:
                    for test, nodes in branches:
                        if self.value(test):
                            self.walk(nodes)
                            break
                case 'macro', name, params, nodes: self.macros[name] = (params, nodes)
                case 'for', names, seq, test, nodes:
                    # Filter in temporary frames so loop.length and loop.last
                    # refer to the retained rows. The enclosing scope stays shared.
                    self.charge(64); rows, items = [], []
                    for x in self.value(seq):
                        if len(names) > 1: self.tick(len(names))
                        self.iters -= 1; require(self.iters >= 0, 'iterations')
                        row = self.made(dict(zip(names, [x] if len(names) == 1 else x, strict=True)))
                        self.frames.append(row)
                        if self.value(test): self.charge(40); rows.append(row); items.append(x)
                        self.frames.pop()
                    n = len(rows)
                    for i, row in enumerate(rows):
                        row['loop'] = self.made(dict(index=i + 1, index0=i, revindex=n - i, revindex0=n - i - 1,
                            first=i == 0, last=i + 1 == n, length=n, previtem=items[i - 1] if i > 0 else UNDEF,
                            nextitem=items[i + 1] if i + 1 < n else UNDEF))
                        self.frames.append(row); self.walk(nodes); self.frames.pop()


def render(template: str, *, max_steps=100000, max_loop_iters=10000, max_output_chars=1000000,
           max_alloc_bytes=8_000_000, max_depth=64, **context) -> str:
    try:
        require(type(template) is str and len(template) <= 1000000, 'source')
        renderer = Renderer(max_steps, max_loop_iters, max_output_chars, max_alloc_bytes, max_depth, context)
        nodes, end = Parser(template.removesuffix('\n'), max_depth).block()
        require(end == 'end')
        renderer.walk(nodes)
        renderer.reserve(renderer.used, str, any(not s.isascii() for s in renderer.out))
        return ''.join(renderer.out)
    except TemplateError: raise
    except (LookupError, TypeError, ValueError, ArithmeticError, AttributeError, RecursionError) as e:
        raise TemplateError('invalid template operation') from e
