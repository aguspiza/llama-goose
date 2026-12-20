// A chat template rendered the way llama.cpp's chat code renders it: the
// conversation and tools as JSON, turned into the template's variables
// (strings marked as the user's input), and the output kept in parts, input
// and not. The JSON is kept as text and read into Jinja values for each
// render, since a render starts from fresh values.
// port-of: common/chat.cpp (common_chat_template, direct_apply_impl, generation_prompt_impl, messages_inp_normalizer, common_chat_template_render, common_chat_get_tts_prompt)
import std;
import exception;
import .jinja;
import .number;
import .jinja_lexer;
import .jinja_parser;
import .jinja_runtime;
import .jinja_caps;
import .peg;

namespace chat_render;

// A parsed template (common_chat_template, without the parser it gets in
// chat): its program, capabilities, and BOS and EOS texts (in keep: a
// template holds no references, so that it can go anywhere).
struct Template {
    prog: jinja::Program = jinja::Program { .. },
    caps: jinja::Caps = jinja::Caps { .. },
    bos_at: i64 = 0,
    bos_len: i64 = 0,
    eos_at: i64 = 0,
    eos_len: i64 = 0,
    // chat's: the dedicated handler, or the autoparser analysis
    handler: Handler = Handler.None,
    analysis: i64 = -1,
}

fn source(t: Template) -> const u8[:] { jinja::asrc[t.prog.src..t.prog.src + t.prog.src_len] }

// The texts templates keep.
var keep: u8[>..] = [];

fn bos(t: Template) -> const u8[:] { keep[t.bos_at..t.bos_at + t.bos_len] }
fn eos(t: Template) -> const u8[:] { keep[t.eos_at..t.eos_at + t.eos_len] }

// A template from its source; it throws jinja::Fail if it does not parse.
fn make_template(src: const u8[:], bos: const u8[:], eos: const u8[:]) -> Template {
    let off, len = jinja::tokenize(src);
    let prog = jinja::parse(off, len);
    let caps = jinja::caps_get(prog);
    let b0 = keep.len;
    keep.append(bos);
    let e0 = keep.len;
    keep.append(eos);
    return Template { prog: prog, caps: caps, bos_at: b0, bos_len: bos.len, eos_at: e0, eos_len: eos.len, .. };
}

enum ToolChoice { Auto, Required, None }

enum ReasoningFormat { None, Auto, DeepseekLegacy, Deepseek }

enum Continue { None, Auto, Reasoning, Content }

// autoparser::generation_params, its JSON as text ("" for none).
struct Gen {
    messages: const u8[:] = "[]",
    tools: const u8[:] = "",
    tool_choice: ToolChoice = ToolChoice.Auto,
    json_schema: const u8[:] = "",
    parallel_tool_calls: bool = true,
    reasoning_format: ReasoningFormat = ReasoningFormat.Auto,
    grammar: const u8[:] = "",
    add_generation_prompt: bool = false,
    continue_final_message: Continue = Continue.None,
    // the message continued: whether there is one, its reasoning and content
    has_continue_msg: bool = false,
    continue_reasoning: const u8[:] = "",
    continue_content: const u8[:] = "",
    enable_thinking: bool = true,
    extra_context: const u8[:] = "",
    add_bos: bool = false,
    add_eos: bool = false,
    mark_input: bool = true,
}

fn has_continuation(g: Gen) -> bool { g.continue_final_message != Continue.None && g.has_continue_msg }

// direct_apply_impl's overrides of the messages and tools, and more context.
struct Override {
    has_messages: bool = false,
    messages: const u8[:] = "",
    has_tools: bool = false,
    tools: const u8[:] = "",
    context: const u8[:] = "",
}

// The rendered prompt: its text, and its parts as (end offset, mark), the
// mark 0 for template text (common_chat_prompt_part).
struct PromptPart { end: i64, mark: u32 }
var prompt: u8[>..<] = [];
var prompt_parts: PromptPart[>..<] = [];

// marks of the prompt's parts; bit 0 is jinja's MARK_INPUT
let MARK_INPUT: u32 = 1;   // from the user's input, its special tokens not parsed
let MARK_MEDIA: u32 = 2;   // one or more media markers, from media_marker content parts

fn is_input(p: PromptPart) -> bool { p.mark != 0 }
fn is_media(p: PromptPart) -> bool { (p.mark & MARK_MEDIA) != 0 }

// The distinct texts of the messages' media_marker parts, joined, and where
// each ends (generation_params::media_markers): set by the caller before a
// render, which marks them with MARK_MEDIA.
var media_markers: u8[>..<] = [];
var media_marker_ends: i64[>..<] = [];

fn media_marker(k: i64) -> const u8[:] {
    let start = if k == 0 { 0 } else { media_marker_ends[k - 1] };
    return media_markers[start..media_marker_ends[k]];
}

fn clear_media_markers() {
    media_markers.clear();
    media_marker_ends.clear();
}

// A marker added, unless it is there already (chat_collect_media_markers).
fn add_media_marker(text: const u8[:]) {
    for k in media_marker_ends.len { if media_marker(k) == text { return; } }
    media_markers.append(text);
    media_marker_ends.push(media_markers.len);
}

// text split at each media marker, as (offset, length, mark) in media_spans:
// a marker gets mark | MARK_INPUT | MARK_MEDIA, the text between them mark
// (chat_split_media_markers). Text with no marker is one span, even empty.
struct MediaSpan { at: i64, len: i64, mark: u32 }
var media_spans: MediaSpan[>..<] = [];

fn split_media_markers(text: const u8[:], mark: u32) {
    media_spans.clear();
    var start = 0;
    while true {
        var pos = -1;
        var hit = -1;
        for k in media_marker_ends.len {
            let m = media_marker(k);
            var p = start;
            while p + m.len <= text.len && text[p..p + m.len] != m { p++; }
            if p + m.len <= text.len && (pos < 0 || p < pos) { pos = p; hit = k; }
        }
        guard hit >= 0 else { break; }
        if pos > start { media_spans.push(MediaSpan { at: start, len: pos - start, mark: mark }); }
        let n = media_marker(hit).len;
        media_spans.push(MediaSpan { at: pos, len: n, mark: mark | MARK_INPUT | MARK_MEDIA });
        start = pos + n;
    }
    if start == 0 || start < text.len { media_spans.push(MediaSpan { at: start, len: text.len - start, mark: mark }); }
}

// The strings inside v split at the media markers (chat_mark_media).
recursive fn mark_media(v: i64) {
    match jinja::kind(v) {
        String => {
            let x = jinja::vals[v];
            let first = jinja::parts.len;
            for j in x.n {
                let p = jinja::parts[x.a + j];
                split_media_markers(jinja::part_bytes(p), p.mark);
                for s in media_spans { jinja::parts.push(jinja::Part { off: p.off + s.at, len: s.len, mark: s.mark }); }
            }
            // the same bytes, in the same place: only the parts change
            jinja::vals[v].a = first;
            jinja::vals[v].n = jinja::parts.len - first;
        },
        Array, Tuple => { for j in jinja::arr_len(v) { mark_media(jinja::arr_at(v, j)); } },
        Object => { for j in jinja::obj_len(v) { mark_media(jinja::obj_value(v, j)); } },
        _ => {},
    }
}

// messages_inp_normalizer: string or typed content, as the template takes it.
fn normalize(t: Template, messages: i64, mark: u32) {
    let only_string = t.caps.supports_string_content && !t.caps.supports_typed_content;
    let only_typed = !t.caps.supports_string_content && t.caps.supports_typed_content;
    guard (only_string || only_typed) && jinja::kind(messages) == jinja::ValKind.Array else { return; }
    for i in jinja::arr_len(messages) {
        let m = jinja::arr_at(messages, i);
        guard jinja::kind(m) == jinja::ValKind.Object else { continue; }
        let it = jinja::obj_get_name(m, "content");
        guard it >= 0 else { continue; }
        if only_typed && jinja::kind(it) == jinja::ValKind.String {
            let part = jinja::mk_object();
            jinja::obj_set_name(part, "type", jinja::mk_str("text", mark));
            jinja::obj_set_name(part, "text", it);
            let parts = jinja::mk_array();
            jinja::arr_push(parts, part);
            jinja::obj_set_name(m, "content", parts);
        } else if only_string && jinja::kind(it) == jinja::ValKind.Array {
            jinja::obj_set_name(m, "content", jinja::mk_str(concat_content_parts(it), mark));
        }
    }
}

// The text parts joined with newlines, none next to a media marker.
fn concat_content_parts(parts: i64) -> u8[>..] {
    var text: u8[>..] = [];
    var last_was_media = false;
    for i in jinja::arr_len(parts) {
        let part = jinja::arr_at(parts, i);
        let ty = jinja::obj_get_name(part, "type");
        let type_name = if ty >= 0 && jinja::kind(ty) == jinja::ValKind.String { jinja::sbytes(ty) } else { "" };
        var add_new_line = true;
        if type_name == "text" {
            add_new_line = !last_was_media && text.len > 0;
            last_was_media = false;
        } else if type_name == "media_marker" {
            add_new_line = false;
            last_was_media = true;
        } else {
            continue;
        }
        if add_new_line { text.push('\n'); }
        let tx = jinja::obj_get_name(part, "text");
        if tx >= 0 && jinja::kind(tx) == jinja::ValKind.String { text.append(jinja::sbytes(tx)); }
    }
    return text;
}

// The keys of a JSON object's text into o, replacing those it has.
fn merge_into(o: i64, json_text: const u8[:], mark: u32) {
    guard json_text.len > 0 else { return; }
    let v = jinja::from_json(json_text, mark);
    guard jinja::kind(v) == jinja::ValKind.Object else { return; }
    for k in jinja::obj_len(v) {
        jinja::obj_set_name(o, jinja::sbytes(jinja::obj_key(v, k)), jinja::obj_value(v, k));
    }
}

// common_chat_template_direct_apply_impl, into prompt and prompt_parts. It
// throws jinja::Fail if the template, or the JSON, fails.
fn direct_apply(t: Template, g: Gen, ov: Override) {
    jinja::reset();
    let c = jinja::new_ctx();
    let mark: u32 = if g.mark_input { jinja::MARK_INPUT } else { 0 };
    // the variables, in llama.cpp's order: later ones replace earlier ones
    let inp = jinja::mk_object();
    var messages = -1;
    if ov.has_messages {
        messages = jinja::from_json(ov.messages, mark);
    } else {
        messages = jinja::from_json(g.messages, mark);
        normalize(t, messages, mark);
    }
    jinja::obj_set_name(inp, "messages", messages);
    jinja::obj_set_name(inp, "bos_token", jinja::mk_str(bos(t), mark));
    jinja::obj_set_name(inp, "eos_token", jinja::mk_str(eos(t), mark));
    jinja::obj_set_name(inp, "enable_thinking", jinja::mk_bool(g.enable_thinking));
    if ov.has_tools || (g.tools.len > 0 && !json_empty(g.tools)) {
        jinja::obj_set_name(inp, "tools", jinja::from_json(if ov.has_tools { ov.tools } else { g.tools }, mark));
    }
    merge_into(inp, g.extra_context, mark);
    merge_into(inp, ov.context, mark);
    if g.add_generation_prompt { jinja::obj_set_name(inp, "add_generation_prompt", jinja::mk_bool(true)); }
    let pr = jinja::obj_get_name(inp, "preserve_reasoning");
    if pr >= 0 && jinja::kind(pr) == jinja::ValKind.Bool { jinja::caps_apply_preserve_reasoning(c, jinja::vals[pr].i != 0); }
    let re = jinja::obj_get_name(inp, "reasoning_effort");
    if re >= 0 && jinja::kind(re) == jinja::ValKind.String && jinja::sbytes(re).len > 0 {
        jinja::caps_apply_reasoning_effort(c, jinja::sbytes(re));
    }
    if media_marker_ends.len > 0 {
        let msgs = jinja::obj_get_name(inp, "messages");
        if msgs >= 0 { mark_media(msgs); }
    }
    for k in jinja::obj_len(inp) {
        jinja::set_var(c, jinja::sbytes(jinja::obj_key(inp, k)), jinja::obj_value(inp, k));
    }
    // bos and eos are the model's, not the user's
    jinja::set_var(c, "bos_token", jinja::mk_str(bos(t), 0));
    jinja::set_var(c, "eos_token", jinja::mk_str(eos(t), 0));
    let r = jinja::render(t.prog, c);

    prompt.clear();
    prompt_parts.clear();
    let v = jinja::vals[r];
    for k in v.n {
        let p = jinja::parts[v.a + k];
        var text = jinja::part_bytes(p);
        // the vocabulary adds them itself
        if k == 0 && g.add_bos && p.mark == 0 && starts_with(text, bos(t)) { text = text[t.bos_len..]; }
        if k == v.n - 1 && g.add_eos && p.mark == 0 && ends_with(text, eos(t)) { text = text[..text.len - t.eos_len]; }
        prompt.append(text);
        prompt_parts.push(PromptPart { end: prompt.len, mark: p.mark });
    }
}

// common_chat_get_tts_prompt: text to speak through the model's "tts"
// template, in a language and a voice ("" for none), into out; false if the
// template fails, with its message in jinja::err. The variables are none of
// them marked as input (common_chat_template_render). The text
// normalization helpers it adds (tts_norm_scan, tts_norm_sub, tts_dict,
// tts_g2p) are not ported: a template that calls them fails.
fn tts_prompt(t: Template, text: const u8[:], language: const u8[:], voice: const u8[:], out: u8[>..]&) -> bool {
    var vars: u8[>..] = [];
    vars.append("{\"messages\":[{\"role\":\"user\",\"content\":");
    jinja::json_string(vars, text);
    vars.append("}],\"language\":");
    jinja::json_string(vars, language);
    vars.append(",\"voice\":");
    jinja::json_string(vars, voice);
    vars.append("}");
    var ok = false;
    fn body() {
        jinja::reset();
        let c = jinja::new_ctx();
        let inp = jinja::from_json(vars, 0);
        for k in jinja::obj_len(inp) {
            jinja::set_var(c, jinja::sbytes(jinja::obj_key(inp, k)), jinja::obj_value(inp, k));
        }
        jinja::set_var(c, "bos_token", jinja::mk_str(bos(t), 0));
        jinja::set_var(c, "eos_token", jinja::mk_str(eos(t), 0));
        let r = jinja::render(t.prog, c);
        out.clear();
        let v = jinja::vals[r];
        for k in v.n { out.append(jinja::part_bytes(jinja::parts[v.a + k])); }
        ok = true;
    }
    exception::try<jinja::Fail>(body);
    return ok;
}

// Whether the JSON text is null, or an empty array or object (json::empty).
fn json_empty(s: const u8[:]) -> bool {
    var i = 0;
    while i < s.len && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r') { i++; }
    if i >= s.len { return true; }
    if starts_with(s[i..], "null") { return true; }
    if s[i] != '[' && s[i] != '{' { return false; }
    var j = i + 1;
    while j < s.len && (s[j] == ' ' || s[j] == '\n' || s[j] == '\t' || s[j] == '\r') { j++; }
    return j < s.len && (s[j] == ']' || s[j] == '}');
}

// The prompt's parts appended, in the shape common_chat_prompt::append keeps
// them: a part next to one of the same mark joins it.
fn append_part(text: const u8[:], mark: u32) {
    guard text.len > 0 else { return; }
    prompt.append(text);
    if prompt_parts.len > 0 && prompt_parts[prompt_parts.len - 1].mark == mark {
        prompt_parts[prompt_parts.len - 1].end = prompt.len;
    } else {
        prompt_parts.push(PromptPart { end: prompt.len, mark: mark });
    }
}

// The parsers append the continued message to the prompt in the generation
// prompt, with mark 0: its reasoning and content marked as input again
// (chat_mark_continuation).
fn mark_continuation(content: const u8[:], reasoning: const u8[:]) {
    guard prompt_parts.len > 0 && gen_prompt.len > 0 else { return; }
    let n = prompt_parts.len;
    let start = if n > 1 { prompt_parts[n - 2].end } else { 0 };
    guard prompt_parts[n - 1].mark == 0 && ends_with(prompt[start..], gen_prompt) else { return; }
    var gp: u8[>..] = [];
    gp.append(gen_prompt);
    // the spans from the end, last first: [tmpl] reasoning [tmpl] content [tmpl]
    var span_at: i64[>..] = [];
    var span_len: i64[>..] = [];
    var end = gp.len;
    for text in [content, reasoning] {
        if text.len == 0 || end < text.len { continue; }
        var pos = end - text.len;
        while pos >= 0 && gp[pos..pos + text.len] != text { pos--; }
        if pos >= 0 {
            span_at.push(pos);
            span_len.push(text.len);
            end = pos;
        }
    }
    guard span_at.len > 0 else { return; }
    prompt.resize(prompt.len - gp.len);
    prompt_parts[n - 1].end = prompt.len;
    if prompt.len == start { prompt_parts.pop(); }
    var at = 0;
    var k = span_at.len;
    while k > 0 {
        k--;
        append_part(gp[at..span_at[k]], 0);
        append_part(gp[span_at[k]..span_at[k] + span_len[k]], MARK_INPUT);
        at = span_at[k] + span_len[k];
    }
    append_part(gp[at..], 0);
}

// What the generation prompt adds: the render with it, past the common
// prefix with the render without it (generation_prompt_impl), into out.
// It throws jinja::Fail.
fn generation_prompt(t: Template, g: Gen, ov: Override, out) {
    var params = g;
    params.add_generation_prompt = false;
    params.continue_final_message = Continue.None;
    direct_apply(t, params, ov);
    var without: u8[>..] = [];
    without.append(prompt);
    params.add_generation_prompt = true;
    direct_apply(t, params, ov);
    var n = 0;
    while n < without.len && n < prompt.len && without[n] == prompt[n] { n++; }
    out.append(prompt[n..]);
}

// A JSON value as compact JSON text (common_json::dump).
recursive fn dump(out: u8[>..]&, v: i64) {
    let x = jinja::vals[v];
    let k = x.kind;
    match k {
        Bool => {
            out.append(if x.i != 0 { "true" } else { "false" }); return;
        },
        Int => {
            format(out, x.i); return;
        },
        Float => {
            number::float_json(out, x.f); return;
        },
        String => {
            jinja::json_string(out, jinja::sbytes(v)); return;
        },
        Array => {
            out.push('[');
            for i in x.n {
                if i > 0 { out.push(','); }
                dump(out, jinja::arr_at(v, i));
            }
            out.push(']');
            return;
        },
        Object => {
            out.push('{');
            for i in jinja::obj_len(v) {
                if i > 0 { out.push(','); }
                jinja::json_string(out, jinja::sbytes(jinja::obj_key(v, i)));
                out.push(':');
                dump(out, jinja::obj_value(v, i));
            }
            out.push('}');
            return;
        },
        _ => {},
    }
    out.append("null");
}

//
// what an apply makes (common_chat_params), besides the prompt
//

enum Format { ContentOnly, PegSimple, PegNative, PegGemma4, PegMinimaxM3 }

// chat_parsers' dedicated handlers.
enum Handler {
    None,       // the autoparser's
    Ministral3, LlmJpHarmony, HarmonyXml, GptOss, MuseSpark, MuseGlimmer, FunctionaryV3_2,
    KimiK2, KimiK3, K2Horizon, Ling3, Cohere2moe, Lfm2, Lfm2_5, GigachatV3, MinimaxM3,
    DeepseekV3_2, Gemma4, Minicpm5, TranslateGemma, Qwen3Coder, Inkling, Apertus1_5, Olala,
}

enum Trigger { Token, Word, Pattern, PatternFull }

// common_grammar_trigger_type's number, as JSON carries it; an unknown one is a word.
fn trigger_number(t: Trigger) -> i64 { match t { Token => 0, Word => 1, Pattern => 2, PatternFull => 3 } }
fn trigger_of(n: i64) -> Trigger {
    match n { 0 => Trigger.Token, 2 => Trigger.Pattern, 3 => Trigger.PatternFull, _ => Trigger.Word }
}

var format = Format.ContentOnly;
var grammar: u8[>..] = [];
var grammar_lazy = false;
var gen_prompt: u8[>..] = [];
var supports_thinking = false;
var thinking_start: u8[>..] = [];
// lists: each item followed by a 0 byte
var thinking_ends: u8[>..] = [];
var preserved_tokens: u8[>..] = [];
var additional_stops: u8[>..] = [];
// triggers: their types, and their values as a list
var trigger_types: Trigger[>..] = [];
var trigger_values: u8[>..] = [];
// the parser of the output: a peg arena, -1 for content only
var parser = -1;
// the message delimiters (common_chat_msg_delimiters): each one's role and
// text, in the handler's order; at a position of a prompt the first that
// matches says whose message starts there
enum Role { System, User, Assistant, Tool }
var delim_roles: Role[>..] = [];
var delim_texts: u8[>..] = [];      // each ended by a NUL

fn clear_params() {
    // a parser knows the special tokens only if it asks (build_chat_peg_parser(inputs.specials, ...))
    peg::use_tokens = false;
    format = Format.ContentOnly;
    grammar.clear();
    grammar_lazy = false;
    gen_prompt.clear();
    supports_thinking = false;
    thinking_start.clear();
    thinking_ends.clear();
    preserved_tokens.clear();
    additional_stops.clear();
    trigger_types.clear();
    trigger_values.clear();
    parser = -1;
    delim_roles.clear();
    delim_texts.clear();
}

fn list_push(l: u8[>..]&, s: const u8[:]) { l.append(s); l.push(0); }

fn add_delim(r: Role, text: const u8[:]) { delim_roles.push(r); list_push(delim_texts, text); }

fn add_trigger(ty: Trigger, value: const u8[:]) { trigger_types.push(ty); list_push(trigger_values, value); }
