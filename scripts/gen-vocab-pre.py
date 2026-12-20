"""Generate llama/vocab_pre.goose from llama.cpp's src/llama-vocab.h and .cpp:
the BPE pre-tokenizer types, what each tokenizer.ggml.pre name sets, and the
regexes each type splits with (llama_vocab_get_bpe_pre, whose patterns are
built with llama-vocab-regex.h's DSL: they become calls to llama/vocab_regex).
These change with almost every new model, so they are generated rather than
ported by hand.

    python scripts/gen-vocab-pre.py <llama.cpp>/src llama/vocab_pre.goose
"""
import re
import sys


def enum_values(header):
    body = re.search(r"enum llama_vocab_pre_type \{(.*?)\};", header, re.S).group(1)
    return re.findall(r"LLAMA_VOCAB_PRE_TYPE_(\w+)\s*=\s*(\d+)", body)


# A variant of enum Pre: LLAMA3 is Llama3, SPARK2_5 is Spark2_5.
def variant(name):
    parts = name.split("_")
    out = parts[0].capitalize()
    for p in parts[1:]:
        out += ("_" if out[-1].isdigit() and p[:1].isdigit() else "") + p.capitalize()
    return out


def goose_name(cpp_value):
    return "Pre." + variant(cpp_value.replace("LLAMA_VOCAB_PRE_TYPE_", ""))


# What a statement in a pre-tokenizer branch of load() becomes.
def goose_statement(stmt):
    stmt = stmt.strip()
    m = re.fullmatch(r"pre_type = (LLAMA_VOCAB_PRE_TYPE_\w+)", stmt)
    if m:
        return f"pre_type = {goose_name(m.group(1))};"
    m = re.fullmatch(r"([\w.]+) = (true|false|LLAMA_TOKEN_NULL)", stmt)
    if m:
        name = m.group(1).replace("normalizer_opts.", "normalizer_")
        value = "TOKEN_NULL" if m.group(2) == "LLAMA_TOKEN_NULL" else m.group(2)
        return f"{name} = {value};"
    m = re.fullmatch(r"metaspace_prepend_scheme = LLAMA_METASPACE_PREPEND_SCHEME_(\w+)", stmt)
    if m:
        return f"metaspace_prepend_scheme = Metaspace.{m.group(1).capitalize()};"
    raise SystemExit(f"gen-vocab-pre: unknown statement in a pre-tokenizer branch: {stmt}")


def pre_names(source):
    """(names, statements) for each `tokenizer_pre == ...` branch of load()."""
    start = source.index("if (tokenizer_pre.empty())")
    end = source.index("} else if (type == LLAMA_VOCAB_TYPE_SPM)", start)
    block = source[start:end]
    branches = []
    for m in re.finditer(r"if \(\s*((?:tokenizer_pre == \"[^\"]*\"\s*(?:\|\|\s*)?)+)\)\s*\{(.*?)\}", block, re.S):
        names = re.findall(r'tokenizer_pre == "([^"]*)"', m.group(1))
        body = re.sub(r"//[^\n]*", "", m.group(2))
        stmts = [goose_statement(s) for s in body.split(";") if s.strip()]
        branches.append((names, stmts))
    return branches


R = "vocab_regex::"

# the DSL's constant sets
DSL_SETS = {"L", "Lu", "Ll", "Lt", "Lm", "Lo", "M", "N", "P", "S", "space", "digit", "han"}


def tokens(text):
    """The C++ tokens of text, without comments."""
    text = re.sub(r"//[^\n]*", "", text)
    spec = r"""\s+|(?P<s>"(?:\\.|[^"\\])*")|(?P<c>'(?:\\.|[^'\\])')|(?P<n>0x[0-9A-Fa-f]+|\d+)|(?P<i>[A-Za-z_][A-Za-z_0-9]*(?:::[A-Za-z_][A-Za-z_0-9]*)*)|(?P<p>==|[(){},;=+|\-~.:])"""
    out = []
    pos = 0
    for m in re.finditer(spec, text):
        if m.start() != pos:
            raise SystemExit(f"gen-vocab-pre: cannot read {text[pos:pos + 40]!r}")
        pos = m.end()
        for kind in "scnip":
            if m.group(kind) is not None:
                out.append((kind, m.group(kind)))
    if pos != len(text):
        raise SystemExit(f"gen-vocab-pre: cannot read {text[pos:pos + 40]!r}")
    return out


def fast_name(fn):
    """unicode_split_llama3_nc is Fast.Llama3Nc."""
    return "vocab_regex::Fast." + variant(fn[len("unicode_split_"):].upper())


class Translator:
    """llama_vocab_get_bpe_pre's body, statement by statement, into Goose. An
    expression's value is (goose, type), type one of set, expr, regex, char,
    str, int, fast: what C++'s overloads and implicit conversions pick."""

    def __init__(self, toks):
        self.toks = toks
        self.i = 0
        self.vars = {}

    def peek(self, k=0):
        return self.toks[self.i + k] if self.i + k < len(self.toks) else (None, None)

    def take(self, want=None):
        t = self.toks[self.i]
        if want is not None and t[1] != want:
            raise SystemExit(f"gen-vocab-pre: expected {want!r}, got {t[1]!r} near token {self.i}")
        self.i += 1
        return t

    # conversions
    def to_expr(self, v):
        g, t = v
        if t == "expr":
            return g
        if t == "set":
            return f"{R}of_set({g})"
        if t == "char" or t == "int":
            return f"{R}of_cpt({g})"
        raise SystemExit(f"gen-vocab-pre: {g} ({t}) is not an expression")

    def to_set(self, v):
        g, t = v
        if t == "set":
            return g
        if t == "char" or t == "int":
            return f"{R}cpt_set({g})"
        raise SystemExit(f"gen-vocab-pre: {g} ({t}) is not a set")

    def to_regex(self, v):
        g, t = v
        if t == "regex":
            return g
        if t == "set" or t == "char":
            return f"{R}regex_of_set({self.to_set(v)})"
        return f"{R}regex({self.to_expr(v)})"

    # expressions: | below + and -, then unary ~ and -, then primaries
    def expr(self):
        left = self.additive()
        while self.peek()[1] == "|":
            self.take()
            right = self.additive()
            if left[1] == "char" and right[1] == "char":
                raise SystemExit("gen-vocab-pre: '|' of two chars is an integer")
            if left[1] in ("set", "char") and right[1] in ("set", "char"):
                left = (f"{R}set_or({self.to_set(left)}, {self.to_set(right)})", "set")
            else:
                left = (f"{R}alt({self.to_expr(left)}, {self.to_expr(right)})", "expr")
        return left

    def additive(self):
        left = self.unary()
        while self.peek()[1] in ("+", "-"):
            op = self.take()[1]
            right = self.unary()
            if left[1] in ("char", "int") and right[1] in ("char", "int"):
                raise SystemExit(f"gen-vocab-pre: '{op}' of two chars is an integer")
            if op == "+":
                left = (f"{R}cat({self.to_expr(left)}, {self.to_expr(right)})", "expr")
            else:
                left = (f"{R}set_minus({self.to_set(left)}, {self.to_set(right)})", "set")
        return left

    def unary(self):
        if self.peek()[1] == "~":
            self.take()
            return (f"{R}set_not({self.to_set(self.unary())})", "set")
        if self.peek()[1] == "-":
            self.take()
            g, t = self.unary()
            if t != "int":
                raise SystemExit("gen-vocab-pre: unary minus of a non-number")
            return (f"-{g}", "int")
        return self.primary()

    def args(self):
        self.take("(")
        out = []
        while self.peek()[1] != ")":
            out.append(self.arg())
            if self.peek()[1] == ",":
                self.take()
        self.take(")")
        return out

    def arg(self):
        if self.peek()[1] == "{":
            self.take()
            items = []
            while self.peek()[1] != "}":
                items.append(self.expr())
                if self.peek()[1] == ",":
                    self.take()
            self.take("}")
            return ("[" + ", ".join(self.to_set(v) for v in items) + "]", "setlist")
        return self.expr()

    def primary(self):
        kind, text = self.take()
        if kind == "p" and text == "(":
            v = self.expr()
            self.take(")")
            return v
        if kind == "s":
            return (text, "str")
        if kind == "c":
            return (text, "char")
        if kind == "n":
            return (text, "int")
        if kind != "i":
            raise SystemExit(f"gen-vocab-pre: unexpected {text!r}")
        if self.peek()[1] != "(":
            if text in self.vars:
                return (text, self.vars[text])
            if text in DSL_SETS:
                return (f"{R}{text}()", "set")
            if text.startswith("unicode_split_"):
                return (fast_name(text), "fast")
            raise SystemExit(f"gen-vocab-pre: unknown name {text}")
        a = self.args()
        one_expr = {"opt", "star", "plus", "icase", "ahead", "not_ahead"}
        if text in one_expr:
            return (f"{R}{text}({self.to_expr(a[0])})", "expr")
        if text == "rep":
            return (f"{R}rep({self.to_expr(a[0])}, {a[1][0]}, {a[2][0]})", "expr")
        if text in ("eol", "word_b"):
            return (f"{R}{text}()", "expr")
        if text == "lit":
            return (f"{R}lit({a[0][0]})", "expr")
        if text in ("any_of", "none_of"):
            return (f"{R}{text}({a[0][0]})", "set")
        if text == "ranges":
            return (f"{R}ranges({a[0][0]})", "set")
        if text == "range":
            fn = "range_str" if a[0][1] == "str" else "range_cpt"
            return (f"{R}{fn}({a[0][0]}, {a[1][0]})", "set")
        if text == "cset":
            return (self.to_set(a[0]), "set")
        if text == "cats":
            return (f"{R}cats({a[0][0]})", "set")
        if text == "llama_vocab_regex":
            return self.regex_of(a)
        raise SystemExit(f"gen-vocab-pre: unknown function {text}")

    def regex_of(self, a):
        if len(a) == 1:
            return (self.to_regex(a[0]), "regex")
        return (f"{R}regex({self.to_expr(a[0])}, {a[1][0]})", "regex")

    # statements
    def statements(self, out, indent, stop):
        """Translates statements until the token stop (not taken) into out."""
        pad = "    " * indent
        while self.peek()[1] not in stop:
            kind, text = self.peek()
            if text == "using":
                while self.take()[1] != ";":
                    pass
            elif text == "const":
                self.take()
                ctype = self.take()[1]
                name = self.take()[1]
                if ctype == "llama_vocab_regex":
                    v = self.regex_of(self.args())
                    t = "regex"
                else:
                    self.take("=")
                    v = self.expr()
                    t = {"cset": "set", "expr": "expr"}[ctype]
                    g = self.to_set(v) if t == "set" else self.to_expr(v)
                    v = (g, t)
                self.take(";")
                self.vars[name] = t
                out.append(f"{pad}let {name} = {v[0]};")
            elif text == "llama_vocab_bpe_pre":
                self.take(), self.take(), self.take(";")
                out.append(f"{pad}var byte_encode = true;")
            elif text == "switch":
                self.switch(out, indent)
            elif text == "res":
                self.take()
                self.take(".")
                field = self.take()[1]
                if field == "byte_encode":
                    self.take("=")
                    value = self.take()[1]
                    out.append(f"{pad}byte_encode = {value};")
                elif self.peek()[1] == ".":
                    self.take()
                    self.take("push_back")
                    v = self.args()[0]
                    out.append(f"{pad}regexes.push({self.to_regex(v)});")
                else:
                    self.take("=")
                    self.take("{")
                    while self.peek()[1] != "}":
                        v = self.expr()
                        out.append(f"{pad}regexes.push({self.to_regex(v)});")
                        if self.peek()[1] == ",":
                            self.take()
                    self.take("}")
                self.take(";")
            elif text == "if":
                self.take(), self.take("("), self.take("type"), self.take("==")
                t = goose_name(self.take()[1])
                self.take(")"), self.take("{")
                out.append(f"{pad}if t == {t} {{")
                self.statements(out, indent + 1, {"}"})
                self.take("}")
                out.append(f"{pad}}}")
            elif text == "{":
                self.take()
                out.append(f"{pad}{{")
                self.statements(out, indent + 1, {"}"})
                self.take("}")
                out.append(f"{pad}}}")
            elif text == "break":
                self.take(), self.take(";")
            elif text == "return":
                self.take(), self.take("res"), self.take(";")
                out.append(f"{pad}return byte_encode;")
            else:
                raise SystemExit(f"gen-vocab-pre: unknown statement at {text!r}")

    def switch(self, out, indent):
        pad = "    " * indent
        self.take("switch"), self.take("("), self.take("type"), self.take(")"), self.take("{")
        default = None
        out.append(f"{pad}match t {{")
        while self.peek()[1] != "}":
            labels = []
            is_default = False
            while self.peek()[1] in ("case", "default"):
                if self.take()[1] == "case":
                    labels.append(goose_name(self.take()[1]).split(".")[-1])
                else:
                    is_default = True
                self.take(":")
            body = []
            self.statements(body, indent + 2, {"case", "default", "}"})
            if is_default:
                default = body
                continue
            out.append(f"{pad}    {', '.join(labels)} => {{")
            out += body
            out.append(f"{pad}    }},")
        self.take("}")
        out.append(f"{pad}    _ => {{")
        out += default
        out.append(f"{pad}    }},")
        out.append(f"{pad}}}")


def bpe_pre(source):
    """llama_vocab_get_bpe_pre as a Goose function's lines."""
    start = source.index("llama_vocab_bpe_pre llama_vocab_get_bpe_pre(enum llama_vocab_pre_type type) {")
    body_start = source.index("{", start) + 1
    end = source.index("\n}\n", body_start)
    tr = Translator(tokens(source[body_start:end]))
    out = [
        "// The regexes a BPE pre-tokenizer type splits text with, applied in order,",
        "// and whether its words are then written in GPT-2's byte-level encoding",
        "// (llama_vocab_get_bpe_pre).",
        "fn get_bpe_pre(t: Pre, regexes: vocab_regex::Regex[>..]&) -> bool {",
    ]
    tr.statements(out, 1, {None})
    out.append("}")
    return out


def main():
    src, dst = sys.argv[1], sys.argv[2]
    header = open(f"{src}/llama-vocab.h", encoding="utf-8").read()
    source = open(f"{src}/llama-vocab.cpp", encoding="utf-8").read()

    out = [
        "// Generated by scripts/gen-vocab-pre.py from llama.cpp src/llama-vocab.h and .cpp.",
        "// port-of: src/llama-vocab.h",
        "import .vocab_regex;",
        "namespace vocab;",
        "",
        "// enum llama_vocab_pre_type",
    ]
    variants = [variant(name) for name, value in sorted(enum_values(header), key=lambda nv: int(nv[1]))]
    out.append("enum Pre {")
    line = "   "
    for v in variants:
        if len(line) + len(v) + 2 > 96:
            out.append(line.rstrip())
            line = "   "
        line += " " + v + ","
    out += [line.rstrip(), "}"]
    out += ["", "// Every type, in the enum's order.", "let PRE_ALL = ["]
    line = "   "
    for v in variants:
        item = f"Pre.{v},"
        if len(line) + len(item) + 1 > 96:
            out.append(line.rstrip())
            line = "   "
        line += " " + item
    out += [line.rstrip(), "];"]

    out += [
        "",
        "// What a BPE vocab's tokenizer.ggml.pre name sets; false for an unknown name.",
        "// The empty name (default, with a warning) is handled by the caller.",
        "fn apply_pre_name(name: const u8[:]) -> bool {",
    ]
    for names, stmts in pre_names(source):
        cond = " || ".join(f'name == "{n}"' for n in names)
        out.append(f"    if {cond} {{")
        for s in stmts:
            out.append(f"        {s}")
        out.append("        return true;")
        out.append("    }")
    out += ["    return false;", "}", ""]

    out += bpe_pre(source)
    out.append("")

    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


if __name__ == "__main__":
    main()
