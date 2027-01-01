"""Small rational calculator for model-written calculations. Never exec model text."""
import ast
from dataclasses import dataclass
from fractions import Fraction
import itertools
import math
import operator as op


OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: lambda x,y: Fraction(x,y),
       ast.Mod: op.mod, ast.FloorDiv: op.floordiv, ast.Pow: op.pow,
       ast.BitXor: op.xor, ast.BitOr: op.or_, ast.BitAnd: op.and_,
       ast.Eq: op.eq, ast.NotEq: op.ne, ast.Lt: op.lt, ast.Gt: op.gt,
       ast.LtE: op.le, ast.GtE: op.ge, ast.In: lambda x,y: x in y, ast.NotIn: lambda x,y: x not in y}
MODULES = {'fractions': {'Fraction': Fraction},
           'math': {'ceil': math.ceil, 'floor': math.floor, 'comb': math.comb, 'perm': math.perm,
                    'factorial': math.factorial, 'gcd': math.gcd},
           'itertools': {'product': itertools.product, 'combinations': itertools.combinations,
                         'permutations': itertools.permutations, 'count': itertools.count}}
NUM = (int,Fraction)
SEQ = (tuple,list,str)


@dataclass(eq=False)
class Function:
    params: list
    body: ast.expr
    scope: dict


def require(condition):
    if not condition:
        raise ValueError('unsupported or out-of-bounds calculation')


class Calculator:
    # No Python globals, dynamic attributes, arbitrary iterators or module loading.
    def __init__(self):
        self.left = 600000
        self.iterations = 65536
        self.printed = None
        self.names = {}
        self.modules = {}

    def charge(self, n=1):
        self.left -= n
        require(self.left >= 0)

    def check(self, x):
        if isinstance(x, NUM):
            require(max(x.numerator.bit_length(),x.denominator.bit_length()) <= 512)
        elif isinstance(x, SEQ):
            require(len(x) <= 4096)
            self.charge(len(x))
            if not isinstance(x,str):
                for item in x:
                    require(isinstance(item, NUM+SEQ))
                    self.check(item)
        return x

    def binary(self, kind, x, y):
        if kind is ast.Mult and isinstance(y,SEQ):
            x,y = y,x
        if kind is ast.Mult and isinstance(x,SEQ):
            require(type(y) is int and 0 <= y <= 4096 and len(x)*y <= 4096)
        elif kind is ast.Add and isinstance(x,SEQ):
            require(type(y) is type(x))
        elif kind is ast.Pow:
            require(isinstance(x,NUM) and type(y) is int and 0 <= y <= 128)
        elif kind in (ast.In,ast.NotIn):
            require(isinstance(y,SEQ+(range,frozenset)))
        elif kind not in (ast.Eq,ast.NotEq):
            require(isinstance(x,NUM) and isinstance(y,NUM))
        return self.check(OPS[kind](x,y))

    def bind(self, target, val, env):
        if isinstance(target,ast.Name):
            env[target.id] = val
        else:
            require(isinstance(target,(ast.Tuple,ast.List)) and isinstance(val,SEQ))
            for t,v in zip(target.elts,val,strict=True):
                self.bind(t,v,env)

    def iterate(self, seq):
        for item in seq:
            self.iterations -= 1
            require(self.iterations >= 0)
            yield self.check(item)

    def items(self, n, env):
        g, = n.generators
        require(not g.is_async)
        local = env.copy()
        for item in self.iterate(self.expr(g.iter,env)):
            self.bind(g.target,item,local)
            if all(self.expr(test,local) for test in g.ifs):
                yield self.expr(n.elt,local)

    def printed_number(self, parts, env):
        # Evaluate only the fields. Never invoke Python's formatting machinery.
        # Keep surrounding text so an intermediate diagnostic cannot turn into
        # an answer just because its last field happens to be a number.
        text = ['']
        values = []
        for part in parts:
            if isinstance(part, ast.Constant):
                text[-1] += part.value
                continue
            require(isinstance(part, ast.FormattedValue)
                    and part.conversion == -1 and part.format_spec is None)
            value = self.expr(part.value, env)
            require(type(value) in (int, Fraction))
            values.append(value)
            text.append('')
        if not values:
            return None
        if len(values) == 1 and text == ['', '']:
            return values[0]
        if not text[0].rstrip().endswith((':', '=')):
            return None
        unit = text[-1].strip()
        if unit and not all(word.isalpha() for word in unit.split('/')):
            return None
        if len(values) == 1:
            return values[0]
        # A fraction and its decimal rendering may share the same label.
        # Other multi-field lines (counts, different units) are diagnostics.
        if (len(values) == 2 and values[0] == values[1]
                and text[1].strip() == (unit + ' =').strip()):
            return values[0]
        return None

    def call(self, n, env):
        if (isinstance(n.func,ast.Name) and n.func.id=='print' and 'print' not in env
                and len(n.args)==1 and isinstance(n.args[0],ast.JoinedStr)):
            require(not n.keywords)
            self.printed = self.printed_number(n.args[0].values,env)
            return None
        args = [self.expr(a,env) for a in n.args]
        kw = {k.arg:self.expr(k.value,env) for k in n.keywords}
        require(len(kw)==len(n.keywords) and kw.keys() <= {'repeat'})
        if isinstance(n.func,ast.Attribute):
            obj, name = n.func.value,n.func.attr
            if isinstance(obj,ast.Name) and obj.id in self.modules and obj.id not in env:
                fn = self.modules[obj.id][name]
            else:
                x = self.expr(obj,env)
                require(not kw and isinstance(x,SEQ))
                self.charge(len(x))
                if name=='count':
                    return x.count(*args)
                require(isinstance(x,str) and len(args)==1)
                if name=='startswith':
                    return x.startswith(args[0])
                if name=='endswith':
                    return x.endswith(args[0])
                if name=='split':
                    return self.check(x.split(args[0]))
                require(name=='join')
                parts = list(self.iterate(args[0]))
                require(sum(map(len,parts))+len(x)*max(len(parts)-1,0)<=4096)
                return self.check(x.join(parts))
        else:
            require(isinstance(n.func,ast.Name))
            name = n.func.id
            if name in env:
                func = env[name]
                require(not kw and isinstance(func,Function))
                return self.expr(func.body,dict(func.scope,**dict(zip(func.params,args,strict=True))))
            if name=='print':
                require(not kw and args)
                self.printed = args[-1]
                return None
            if name=='float':
                require(not kw and len(args)==1 and isinstance(args[0],NUM))
                return args[0]  # keep exact values even in display conversions
            fn = self.names.get(name, {'len':len,'range':range,'next':next,'sum':sum,'list':list,'any':any,'all':all,
                                       'abs':abs,'int':int,'min':min,'max':max}.get(name))
            require(fn is not None)
        require(not kw or fn is itertools.product)
        if fn in (itertools.combinations,itertools.permutations,itertools.product):
            pools = args if fn is itertools.product else args[:1]
            require(all(isinstance(a,SEQ+(range,)) and len(a)<=4096 for a in pools))
            require(type(kw.get('repeat',1)) is int and 0<=kw.get('repeat',1)<=128)
            width = kw.get('repeat',1)*len(args) if fn is itertools.product else (args[1] if len(args)>1 else len(args[0]))
            require(type(width) is int and 0<=width<=128)
            self.charge(sum(map(len,pools)))
        elif fn in (math.comb,math.perm,math.factorial):
            require(all(type(a) is int and 0<=a<=512 for a in args))
        elif fn is sum and len(args)==1:
            value = 0
            for x in self.iterate(args[0]):
                require(isinstance(x,NUM))
                value = self.check(value+x)
            return value
        elif fn in (list,min,max,any,all) and len(args)==1:
            args = [self.iterate(args[0])]
        elif fn in (Fraction,abs,itertools.count,math.ceil,math.floor,math.gcd,range):
            require(all(isinstance(a,NUM) for a in args))
        else:
            require(fn in (len,int,next,min,max))
        value = fn(*args,**kw)
        if fn is range:
            require(len(value)<=65536)
        return self.check(value)

    def function(self, args, body, env):
        require(not (args.defaults or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg))
        return Function([a.arg for a in args.args],body,env)

    def expr(self, n, env):
        self.charge()
        match n:
            case ast.Constant(value=x):
                require(type(x) in (int,bool,float,str))
                return self.check(Fraction(str(x)) if type(x) is float else x)
            case ast.Name(id=name):
                return env[name]
            case ast.BinOp():
                return self.binary(type(n.op),self.expr(n.left,env),self.expr(n.right,env))
            case ast.UnaryOp():
                x = self.expr(n.operand,env)
                return {ast.USub:op.neg,ast.UAdd:op.pos,ast.Not:op.not_}[type(n.op)](x)
            case ast.BoolOp():
                for part in n.values:
                    x = self.expr(part,env)
                    if bool(x)==isinstance(n.op,ast.Or):
                        break
                return x
            case ast.Compare():
                x = self.expr(n.left,env)
                for oper,rhs in zip(n.ops,n.comparators):
                    y = self.expr(rhs,env)
                    if not self.binary(type(oper),x,y):
                        return False
                    x = y
                return True
            case ast.Tuple() | ast.List():
                xs = [self.expr(e,env) for e in n.elts]
                return self.check(tuple(xs) if isinstance(n,ast.Tuple) else xs)
            case ast.Set():
                return frozenset(self.check([self.expr(e,env) for e in n.elts]))
            case ast.Subscript():
                xs = self.expr(n.value,env)
                require(isinstance(xs,SEQ))
                return xs[self.expr(n.slice,env)]
            case ast.Call():
                return self.call(n,env)
            case ast.ListComp():
                return self.check(list(itertools.islice(self.items(n,env),4097)))
            case ast.GeneratorExp():
                return self.items(n,env)
            case ast.Lambda():
                return self.function(n.args,n.body,env)
        raise ValueError('unsupported expression')

    def run(self, statements, env):
        for n in statements:
            self.charge()
            match n:
                case ast.ImportFrom(level=0):
                    for item in n.names:
                        self.names[item.asname or item.name] = MODULES[n.module][item.name]
                case ast.Import():
                    for item in n.names:
                        self.modules[item.asname or item.name] = MODULES[item.name]
                case ast.FunctionDef(body=[ast.Return(value=v)], decorator_list=[]):
                    env[n.name] = self.function(n.args,v,env)
                case ast.Assign():
                    val = self.expr(n.value,env)
                    for target in n.targets:
                        self.bind(target,val,env)
                case ast.AugAssign(target=ast.Name(id=name)):
                    env[name] = self.binary(type(n.op),env[name],self.expr(n.value,env))
                case ast.For(orelse=[]):
                    for item in self.iterate(self.expr(n.iter,env)):
                        self.bind(n.target,item,env)
                        if self.run(n.body,env) is ast.Break:
                            break
                case ast.If():
                    signal = self.run(n.body if self.expr(n.test,env) else n.orelse,env)
                    if signal is not None:
                        return signal
                case ast.Break() | ast.Continue():
                    return type(n)
                case ast.Expr(value=v):
                    self.expr(v,env)
                case _:
                    raise ValueError('unsupported statement')


def calculate(text):
    """Use the explicit answer or the last printed value. Fail closed."""
    try:
        require(len(text)<=4096)
        tree = ast.parse(text)
        require(sum(1 for _ in ast.walk(tree))<=600)
        env = {}
        calc = Calculator()
        require(not calc.run(tree.body,env))
        answer = env.get('answer',calc.printed)
        require(type(answer) in (int,Fraction))
        return str(answer)
    except (ArithmeticError,LookupError,RecursionError,StopIteration,SyntaxError,TypeError,ValueError) as e:
        raise ValueError('calculation unavailable') from e
